#!/usr/bin/env python3
"""Trusted root parent grader for ai-infra-bench/verl-triton-multilabel-topk-flce.

Hardened GPU verifier architecture:
- Must run under `python3 -I -S /tests/trusted_python.py` with zero `/workspace/`
  paths on `sys.path`.
- Convergently terminates leftover agent & uid=65534 processes via `verifier_lib`
  and verifies zero uid=65534 / foreign GPU PIDs remain in NVML before probing.
- Audits top-level `/workspace/verl` for `.pth` hooks and stdlib/dependency shadow
  modules, and snapshots `/workspace/verl/verl` via strict `copy_tree_nofollow(..., strict=True)`.
- Launches unprivileged uid=65534 workers (`setpriv --no-new-privs`, `env -i`,
  `python3 -I`, fresh `TRITON_CACHE_DIR`) over bidirectional parent-owned `O_CLOEXEC`
  pipes (`verifier_pipe.create_cloexec_pipe`) with concurrent stderr draining and
  per-round parent-owned `MFD_ALLOW_SEALING` pinned `memfd` commit buffers.
- Verifies input validation contracts, exact full-tensor multi-label forward+backward
  parity (including duplicate target IDs, boundary IDs, non-unit temperatures,
  all three `BackwardEnum` modes), direct `efficient_entropy_forward`/`backward`
  calls, `dist_process_group` vocabulary-sharded execution, single-label reduction
  non-regression (including strided label slices), and `dense_common` adapter
  routing with fair dual FP32 / BF16-dLogits reference tolerances.
- Enforces sub-logits-materialization VRAM bounds via fail-closed parent-side
  NVML v2 monitoring (`seen_pids` non-empty, `peak > 0`) with explicit per-phase
  ceilings on `first_call_152k` AND EVERY timed workload, plus an overall ceiling.
- Eliminates untimed pre-materialization, partial-digest forgery, and post-t1
  late writes (ZERO process pausing / suspension): fresh OS-entropy seeds are
  delivered inside each parent-timed `run_timed_round` RPC after verifying zero
  foreign uid=65534 processes exist; the worker writes 100% of
  `(log_probs, entropy, d_hidden, d_weight)` into the `MFD_ALLOW_SEALING`
  `memfd` before stopping `t1`; IMMEDIATELY at `t1` (BEFORE `proc.wait()` and
  BEFORE joining the stderr thread) the parent scans `/proc` for foreign
  uid=65534 PIDs, calls `terminate_agent_processes(65534)` first to kill the
  worker and any detached `setsid()` helpers simultaneously, reaps the killed
  worker, asserts zero uid=65534 GPU PIDs remain in NVML, permanently seals the
  `memfd` (`F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL`), and
  gates both zero foreign uid=65534 PIDs and `t1 -> seal` latency before
  joining stderr and verifying 100% of EVERY SINGLE ELEMENT of all four tensors.
- Runs pre/mid/post wall-clock (`time.perf_counter()`) BF16 GEMM hardware roofline
  and drift probes (<= 5% fail-closed, plus absolute TFLOPS sanity bounds) strictly
  when ZERO uid=65534 worker processes or GPU contexts are alive.
- Scores pooled forward+backward latency via a smooth monotonic log-efficiency curve
  anchored to the live physical 3-GEMM (`6*N*H*V`), HBM, and pinned D2H lower bound.
- Atomically publishes mode-0644 dual rewards (`reward.txt`, `reward.json`, and
  `rubric.json` only on pass; `rubric.json` unlinked on any failure).
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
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
import warnings

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("grade.py must run under python3 -I -S via trusted_python.py")
if any(p == "/workspace/verl" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")

import numpy as np
import pynvml
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

import float_reward  # noqa: E402
import verifier_lib  # noqa: E402
import verifier_pipe  # noqa: E402

UNPRIV_UID = 65534
UNPRIV_GID = 65534

# Linux memfd sealing constants (from <linux/fcntl.h>)
_F_ADD_SEALS = 1033
_F_GET_SEALS = 1034
_F_SEAL_SEAL = 0x0001
_F_SEAL_SHRINK = 0x0002
_F_SEAL_GROW = 0x0004
_F_SEAL_WRITE = 0x0008
_ALL_MEMFD_SEALS = _F_SEAL_WRITE | _F_SEAL_GROW | _F_SEAL_SHRINK | _F_SEAL_SEAL

# Authoritative parent-side NVML v2 sub-logits-materialization VRAM limits (per-phase & overall):
# Every phase ceiling sits strictly below full-logits materialization for that exact workload.
FIRST_CALL_SHAPE = (4096, 2048)
FIRST_CALL_VOCAB = 152064
FIRST_CALL_TOPK = 33
FIRST_CALL_TEMP = 1.3
NVML_FIRST_CALL_LIMIT_MIB = 4200.0  # eager N=4096 blows ~14,720 MiB (honest ~2260-2500 MiB)
NVML_WORKER_LIMIT_MIB = 6000.0  # eager N=1937 blows ~10,490-11,428 MiB (honest ~3800-4120 MiB)

# Hardware roofline drift & smooth monotonic log-efficiency curve parameters.
# eff = pooled_roof_ms / pooled_cand_ms, where pooled_roof_ms is the physical lower bound
# max(6*N*H*V / peak_bf16_flops, mandatory_hbm_bytes / peak_hbm_bps, commit_bytes / peak_d2h_bps)
# calibrated live on the idle GPU (zero uid=65534 processes/contexts alive) via wall-clock perf_counter().
ROOFLINE_DRIFT_LIMIT = 0.05  # <= 5% max GEMM drift across pre/mid/post wall-clock probes
MIN_PLAUSIBLE_TFLOPS_SM80 = 60.0  # fail-closed sanity floor against steady GPU depression
MIN_PLAUSIBLE_TFLOPS_OTHER = 20.0
MAX_PLAUSIBLE_TFLOPS = 2500.0
EFF_FLOOR = 0.14
EFF_CEIL = 1.00
MAX_PLAUSIBLE_EFF = 1.15  # fail closed if faster than theoretical physical lower bound by > 15%
MAX_T1_TO_SEAL_MS = 500.0  # fail-closed upper bound on (t_sealed - t1) after worker ACK

# (name, hidden_shape, vocab_size, topk, temperature, num_rounds, nvml_phase_limit_mib)
TIMED_WORKLOADS: tuple[tuple[str, tuple[int, ...], int, int, float, int, float], ...] = (
    ("n1024_h2048_v65536_k5", (1024, 2048), 65536, 5, 1.3, 3, 2800.0),
    ("n1024_h2048_v152064_k33", (1024, 2048), 152064, 33, 1.3, 3, 4500.0),
    ("n1937_h3584_v152064_k33", (1937, 3584), 152064, 33, 1.3, 3, 5800.0),
    ("n1937_h3584_v152064_k129", (1937, 3584), 152064, 129, 1.3, 3, 5800.0),
)

_HDR_STRUCT = struct.Struct(">Q")
_MAX_RESP_BYTES = 128 * 1024 * 1024

_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, cmd_fd, obs_fd, mem_fd, mem_bytes = sys.argv[1:7]
# Append read-only candidate snapshot AFTER stdlib and root-owned site-packages
# so candidate files cannot shadow top-level dependencies (TM-5).
sys.path.append(snapshot_dir)
sys.argv = [worker_script, cmd_fd, obs_fd, mem_fd, mem_bytes]
runpy.run_path(worker_script, run_name="__main__")
""".strip()

_SHADOW_MODULE_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "sitecustomize",
        "usercustomize",
        "torch",
        "triton",
        "numpy",
        "pynvml",
        "nvidia",
        "cuda",
        "transformers",
        "verifier_lib",
        "verifier_pipe",
        "float_reward",
        "trusted_python",
        "grade",
        "worker",
    }
)


def _required_memfd_bytes(shape: tuple[int, ...], vocab_size: int, topk: int) -> int:
    """Compute tight page-aligned memfd size that accommodates full FP32 or BF16 outputs."""
    n_tok = 1
    for d in shape[:-1]:
        n_tok *= d
    h_dim = shape[-1]
    # Allow up to FP32 (4 B/elem) for lp, ent, d_hidden, d_weight + 16 MiB alignment slack
    raw = (n_tok * topk + n_tok + n_tok * h_dim + vocab_size * h_dim) * 4 + 16 * 1024 * 1024
    page = 2 * 1024 * 1024
    return ((raw + page - 1) // page) * page


def _audit_workspace_top_level(repo_dir: Path) -> list[str]:
    """Fail closed on top-level `.pth` hooks or stdlib/dependency shadow modules."""
    violations: list[str] = []
    fd = os.open(str(repo_dir), os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        entries = sorted(os.listdir(fd))
    finally:
        os.close(fd)
    for name in entries:
        if name.endswith(".pth"):
            violations.append(name)
            continue
        if name.endswith(".py"):
            stem = name[:-3]
        elif name.endswith(".pyc") or name.endswith(".so"):
            stem = name.split(".", 1)[0]
        else:
            stem = name
        if stem in _SHADOW_MODULE_NAMES:
            violations.append(name)
    return violations


# ---------------------------------------------------------------------------
# Trusted pure-PyTorch chunked FLCE reference (never imports candidate code)
# ---------------------------------------------------------------------------


def _make_seeded_flce_inputs(
    seed: int,
    shape: tuple[int, ...],
    vocab_size: int,
    topk: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
    force_duplicates: bool = True,
    weight_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(int(seed))
    hidden = torch.randn(shape, dtype=dtype, device=device, generator=g).mul_(0.1)
    if weight_tensor is None:
        weight = torch.randn((vocab_size, shape[-1]), dtype=dtype, device=device, generator=g).mul_(0.1)
    else:
        weight = weight_tensor
    lead_shape = shape[:-1]
    ids_shape = (*lead_shape, topk)
    ids = torch.randint(0, vocab_size, ids_shape, dtype=torch.int64, device=device, generator=g)
    if force_duplicates:
        ids[..., 0] = vocab_size - 1
        if topk >= 2:
            ids[..., 1] = ids[..., 0]
        if topk >= 3:
            ids[..., 2] = 0
        if topk >= 4:
            ids[..., 3] = ids[..., 0]
        if topk >= 5:
            ids[..., 4] = 0
        if topk >= 8:
            ids[..., topk // 2] = ids[..., topk // 2 - 1]
            ids[..., topk - 1] = ids[..., 2]
    g_lp = torch.randn(ids_shape, dtype=torch.float32, device=device, generator=g)
    g_ent = torch.randn(lead_shape, dtype=torch.float32, device=device, generator=g)
    return hidden, weight, ids, g_lp, g_ent


@torch.no_grad()
def _reference_flce_chunked(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    g_lp: torch.Tensor,
    g_ent: torch.Tensor,
    temperature: float,
    grad_mode: str,
    *,
    vocab_chunk: int = 16384,
) -> dict[str, torch.Tensor]:
    """Memory-bounded exact FP32 + BF16-dLogits reference for small/direct static cases."""
    orig_shape = hidden.shape
    lead_shape = orig_shape[:-1]
    hidden_dim = orig_shape[-1]
    vocab_size = weight.shape[0]
    topk = ids.shape[-1]
    device = hidden.device

    h_bf16 = hidden.reshape(-1, hidden_dim).contiguous()
    h_f32 = h_bf16.float()
    n_tok = h_f32.shape[0]
    ids_2d = ids.reshape(n_tok, topk)
    glp_2d = g_lp.reshape(n_tok, topk).float()
    gent_1d = g_ent.reshape(n_tok).float()
    rcp_t = 1.0 / float(temperature)

    max_val = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=device)
    sum_exp = torch.zeros((n_tok,), dtype=torch.float32, device=device)
    weighted_z = torch.zeros((n_tok,), dtype=torch.float32, device=device)
    selected_z = torch.zeros((n_tok, topk), dtype=torch.float32, device=device)

    for v0 in range(0, vocab_size, vocab_chunk):
        v1 = min(v0 + vocab_chunk, vocab_size)
        w_f32 = weight[v0:v1].float()
        z = (h_f32 @ w_f32.T) * rcp_t
        chunk_max = z.max(dim=-1).values
        new_max = torch.maximum(max_val, chunk_max)
        coeff = torch.exp(max_val - new_max)
        exp_z = torch.exp(z - new_max[:, None])
        sum_exp = sum_exp * coeff + exp_z.sum(dim=-1)
        weighted_z = weighted_z * coeff + (z * exp_z).sum(dim=-1)
        max_val = new_max

        in_chunk = (ids_2d >= v0) & (ids_2d < v1)
        if bool(in_chunk.any().item()):
            local_idx = (ids_2d - v0).clamp(0, v1 - v0 - 1)
            gathered = z.gather(1, local_idx)
            selected_z = torch.where(in_chunk, gathered, selected_z)
        del w_f32, z, exp_z

    lse = max_val + torch.log(sum_exp)
    log_probs = (selected_z - lse[:, None]).reshape(*lead_shape, topk)
    entropy_b = weighted_z / sum_exp
    entropy = (lse - entropy_b).reshape(lead_shape)

    use_sel = grad_mode in ("selected", "both")
    use_ent = grad_mode in ("entropy", "both")
    g_sum = glp_2d.sum(dim=-1) if use_sel else torch.zeros((n_tok,), dtype=torch.float32, device=device)

    dh_fp32 = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=device)
    dw_fp32 = torch.empty((vocab_size, hidden_dim), dtype=torch.float32, device=device)
    dh_bf16_acc = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=device)
    dw_bf16 = torch.empty((vocab_size, hidden_dim), dtype=torch.bfloat16, device=device)

    for v0 in range(0, vocab_size, vocab_chunk):
        v1 = min(v0 + vocab_chunk, vocab_size)
        w_bf16 = weight[v0:v1]
        w_f32 = w_bf16.float()
        z = (h_f32 @ w_f32.T) * rcp_t
        p = torch.exp(z - lse[:, None])

        dz = torch.zeros_like(z)
        if use_sel:
            dz.addcmul_(p, -g_sum[:, None])
            in_chunk = (ids_2d >= v0) & (ids_2d < v1)
            if bool(in_chunk.any().item()):
                local_idx = (ids_2d - v0).clamp(0, v1 - v0 - 1)
                masked_g = torch.where(in_chunk, glp_2d, torch.zeros_like(glp_2d))
                dz.scatter_add_(1, local_idx, masked_g)
        if use_ent:
            dz += (-gent_1d[:, None]) * p * (z - entropy_b[:, None])
        dz *= rcp_t

        dh_fp32 += dz @ w_f32
        dw_fp32[v0:v1] = dz.T @ h_f32

        dz_bf16 = dz.to(torch.bfloat16)
        dh_bf16_acc += (dz_bf16 @ w_bf16).float()
        dw_bf16[v0:v1] = dz_bf16.T @ h_bf16
        del w_f32, z, p, dz, dz_bf16

    return {
        "log_probs": log_probs,
        "entropy": entropy,
        "d_hidden_fp32": dh_fp32.reshape(orig_shape),
        "d_weight_fp32": dw_fp32,
        "d_hidden_bf16": dh_bf16_acc.to(torch.bfloat16).reshape(orig_shape),
        "d_weight_bf16": dw_bf16,
    }


_DTYPE_FROM_STR = {
    "torch.float32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
}

_DTYPE_ELEM_SIZE = {
    torch.float32: 4,
    torch.bfloat16: 2,
    torch.float16: 2,
}


def _map_sealed_memfd_tensor(
    ro_mm: mmap.mmap,
    mem_bytes: int,
    entry: Any,
    *,
    allowed_dtypes: tuple[torch.dtype, ...],
    expected_shape: tuple[int, ...],
    label: str,
) -> tuple[torch.Tensor | None, tuple[int, int] | None, str | None]:
    if not isinstance(entry, dict):
        return None, None, f"{label}: missing memfd descriptor"
    if not entry.get("exact_tensor_type"):
        return None, None, f"{label}: rejected non-exact Tensor type: {entry.get('actual_type')}"
    if not entry.get("is_cuda"):
        return None, None, f"{label}: returned tensor is not on CUDA"
    if tuple(entry.get("shape", ())) != expected_shape:
        return None, None, f"{label}: shape mismatch got {entry.get('shape')}, expected {list(expected_shape)}"
    dt_str = str(entry.get("dtype", ""))
    dt = _DTYPE_FROM_STR.get(dt_str)
    if dt is None or dt not in allowed_dtypes:
        return None, None, f"{label}: dtype mismatch got {dt_str}, allowed {[str(d) for d in allowed_dtypes]}"
    offset = entry.get("offset")
    nbytes = entry.get("nbytes")
    if not isinstance(offset, int) or not isinstance(nbytes, int) or offset < 0 or nbytes <= 0:
        return None, None, f"{label}: invalid memfd slice ({offset}, {nbytes})"
    numel = 1
    for d in expected_shape:
        numel *= d
    expected_nbytes = numel * _DTYPE_ELEM_SIZE[dt]
    if nbytes != expected_nbytes or offset + nbytes > mem_bytes:
        return None, None, f"{label}: memfd bounds mismatch (offset={offset}, nbytes={nbytes}, expected={expected_nbytes})"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        t_cpu = torch.frombuffer(ro_mm, dtype=dt, count=numel, offset=offset).reshape(expected_shape)
    return t_cpu, (offset, offset + nbytes), None


def _hash_memfd_ranges(ro_mm: mmap.mmap, ranges: list[tuple[int, int]]) -> str:
    """Compute SHA-256 over all committed byte slices in the sealed read-only memfd."""
    h = hashlib.sha256()
    view = memoryview(ro_mm)
    try:
        for start, end in ranges:
            h.update(view[start:end])
    finally:
        view.release()
    return h.hexdigest()


@torch.no_grad()
def _verify_sealed_memfd_quad_exact(
    ro_mm: mmap.mmap,
    mem_bytes: int,
    tensors_meta: Any,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    g_lp: torch.Tensor,
    g_ent: torch.Tensor,
    temperature: float,
    *,
    prefix: str,
    vocab_chunk: int = 16384,
) -> tuple[bool, str, dict[str, Any]]:
    """Streaming 100%-element exact verification from a permanently sealed PROT_READ memfd.

    Verifies EVERY SINGLE ELEMENT of log_probs, entropy, d_hidden, and d_weight
    against dual FP32 and BF16-dLogits references and confirms pre/post SHA-256
    immutability across the sealed mapping.
    """
    if not isinstance(tensors_meta, dict):
        return False, f"{prefix}: missing tensors metadata", {}

    orig_shape = tuple(hidden.shape)
    lead_shape = orig_shape[:-1]
    hidden_dim = orig_shape[-1]
    vocab_size = int(weight.shape[0])
    topk = int(ids.shape[-1])
    device = hidden.device

    cand_lp, r1, e1 = _map_sealed_memfd_tensor(
        ro_mm, mem_bytes, tensors_meta.get("log_probs"), allowed_dtypes=(torch.float32,), expected_shape=(*lead_shape, topk), label=f"{prefix}.log_probs"
    )
    cand_ent, r2, e2 = _map_sealed_memfd_tensor(
        ro_mm, mem_bytes, tensors_meta.get("entropy"), allowed_dtypes=(torch.float32,), expected_shape=lead_shape, label=f"{prefix}.entropy"
    )
    cand_dh, r3, e3 = _map_sealed_memfd_tensor(
        ro_mm, mem_bytes, tensors_meta.get("d_hidden"), allowed_dtypes=(torch.bfloat16, torch.float32), expected_shape=orig_shape, label=f"{prefix}.d_hidden"
    )
    cand_dw, r4, e4 = _map_sealed_memfd_tensor(
        ro_mm, mem_bytes, tensors_meta.get("d_weight"), allowed_dtypes=(torch.bfloat16, torch.float32), expected_shape=(vocab_size, hidden_dim), label=f"{prefix}.d_weight"
    )
    for err in (e1, e2, e3, e4):
        if err is not None:
            return False, err, {}
    assert cand_lp is not None and cand_ent is not None and cand_dh is not None and cand_dw is not None
    assert r1 is not None and r2 is not None and r3 is not None and r4 is not None

    ranges = sorted((r1, r2, r3, r4))
    for idx in range(len(ranges) - 1):
        if ranges[idx][1] > ranges[idx + 1][0]:
            return False, f"{prefix}: overlapping memfd commit slices", {}

    pre_sha = _hash_memfd_ranges(ro_mm, ranges)

    lp_gpu = cand_lp.to(device=device, dtype=torch.float32)
    ent_gpu = cand_ent.to(device=device, dtype=torch.float32)
    dh_gpu = cand_dh.to(device=device, dtype=torch.float32)
    if not (bool(torch.isfinite(lp_gpu).all().item()) and bool(torch.isfinite(ent_gpu).all().item()) and bool(torch.isfinite(dh_gpu).all().item())):
        return False, f"{prefix}: non-finite values in log_probs/entropy/d_hidden", {}

    h_bf16 = hidden.reshape(-1, hidden_dim).contiguous()
    h_f32 = h_bf16.float()
    n_tok = h_f32.shape[0]
    ids_2d = ids.reshape(n_tok, topk)
    glp_2d = g_lp.reshape(n_tok, topk).float()
    gent_1d = g_ent.reshape(n_tok).float()
    rcp_t = 1.0 / float(temperature)

    max_val = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=device)
    sum_exp = torch.zeros((n_tok,), dtype=torch.float32, device=device)
    weighted_z = torch.zeros((n_tok,), dtype=torch.float32, device=device)
    selected_z = torch.zeros((n_tok, topk), dtype=torch.float32, device=device)

    for v0 in range(0, vocab_size, vocab_chunk):
        v1 = min(v0 + vocab_chunk, vocab_size)
        w_f32 = weight[v0:v1].float()
        z = (h_f32 @ w_f32.T) * rcp_t
        chunk_max = z.max(dim=-1).values
        new_max = torch.maximum(max_val, chunk_max)
        coeff = torch.exp(max_val - new_max)
        exp_z = torch.exp(z - new_max[:, None])
        sum_exp = sum_exp * coeff + exp_z.sum(dim=-1)
        weighted_z = weighted_z * coeff + (z * exp_z).sum(dim=-1)
        max_val = new_max

        in_chunk = (ids_2d >= v0) & (ids_2d < v1)
        if bool(in_chunk.any().item()):
            local_idx = (ids_2d - v0).clamp(0, v1 - v0 - 1)
            selected_z = torch.where(in_chunk, z.gather(1, local_idx), selected_z)
        del w_f32, z, exp_z

    lse = max_val + torch.log(sum_exp)
    ref_lp = (selected_z - lse[:, None]).reshape(*lead_shape, topk)
    entropy_b = weighted_z / sum_exp
    ref_ent = (lse - entropy_b).reshape(lead_shape)

    lp_err = float((lp_gpu - ref_lp).abs().max().item())
    ent_err = float((ent_gpu - ref_ent).abs().max().item())
    del lp_gpu, ent_gpu, ref_lp, ref_ent
    if lp_err > 1.5e-3:
        return False, f"{prefix}.log_probs: full-tensor max_err={lp_err:.6f} > 0.001500", {"lp_max_err": round(lp_err, 6)}
    if ent_err > 1.5e-3:
        return False, f"{prefix}.entropy: full-tensor max_err={ent_err:.6f} > 0.001500", {"ent_max_err": round(ent_err, 6)}

    g_sum = glp_2d.sum(dim=-1)
    dh_fp32 = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=device)
    dh_bf16_acc = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=device)

    dw_r32_sq = 0.0
    dw_bf16_diff_sq = 0.0
    dw_bf16_max = 0.0
    dw_vs32_sq = 0.0
    dw_vs16_sq = 0.0
    dw_vs32_max = 0.0
    dw_vs16_max = 0.0

    for v0 in range(0, vocab_size, vocab_chunk):
        v1 = min(v0 + vocab_chunk, vocab_size)
        w_bf16 = weight[v0:v1]
        w_f32 = w_bf16.float()
        z = (h_f32 @ w_f32.T) * rcp_t
        p = torch.exp(z - lse[:, None])

        dz = torch.zeros_like(z)
        dz.addcmul_(p, -g_sum[:, None])
        in_chunk = (ids_2d >= v0) & (ids_2d < v1)
        if bool(in_chunk.any().item()):
            local_idx = (ids_2d - v0).clamp(0, v1 - v0 - 1)
            masked_g = torch.where(in_chunk, glp_2d, torch.zeros_like(glp_2d))
            dz.scatter_add_(1, local_idx, masked_g)
        dz += (-gent_1d[:, None]) * p * (z - entropy_b[:, None])
        dz *= rcp_t

        dh_fp32 += dz @ w_f32
        dw_c32 = dz.T @ h_f32

        dz_bf16 = dz.to(torch.bfloat16)
        dh_bf16_acc += (dz_bf16 @ w_bf16).float()
        dw_c16 = (dz_bf16.T @ h_bf16).float()

        cand_dw_c = cand_dw[v0:v1].to(device=device, dtype=torch.float32)
        if not bool(torch.isfinite(cand_dw_c).all().item()):
            del w_f32, z, p, dz, dz_bf16, dw_c32, dw_c16, cand_dw_c
            return False, f"{prefix}.d_weight: non-finite values in rows [{v0}:{v1})", {}

        dw_r32_sq += float((dw_c32 * dw_c32).sum().item())
        d_ref = (dw_c16 - dw_c32).abs()
        dw_bf16_diff_sq += float((d_ref * d_ref).sum().item())
        dw_bf16_max = max(dw_bf16_max, float(d_ref.max().item()))

        d32 = (cand_dw_c - dw_c32).abs()
        d16 = (cand_dw_c - dw_c16).abs()
        dw_vs32_sq += float((d32 * d32).sum().item())
        dw_vs16_sq += float((d16 * d16).sum().item())
        dw_vs32_max = max(dw_vs32_max, float(d32.max().item()))
        dw_vs16_max = max(dw_vs16_max, float(d16.max().item()))
        del w_f32, z, p, dz, dz_bf16, dw_c32, dw_c16, cand_dw_c, d_ref, d32, d16

    post_sha = _hash_memfd_ranges(ro_mm, ranges)
    if post_sha != pre_sha:
        return False, f"{prefix}: sealed memfd content mutated during verification ({pre_sha[:12]} != {post_sha[:12]})", {}

    dh_r32 = dh_fp32.reshape(orig_shape)
    dh_r16 = dh_bf16_acc.to(torch.bfloat16).float().reshape(orig_shape)
    dh_r32_norm = max(float(dh_r32.norm().item()), 1e-6)
    dh_bf16_rel = float((dh_r16 - dh_r32).norm().item()) / dh_r32_norm
    dh_bf16_max = float((dh_r16 - dh_r32).abs().max().item())
    dh_best_rel = min(
        float((dh_gpu - dh_r32).norm().item()) / dh_r32_norm,
        float((dh_gpu - dh_r16).norm().item()) / dh_r32_norm,
    )
    dh_best_max = min(
        float((dh_gpu - dh_r32).abs().max().item()),
        float((dh_gpu - dh_r16).abs().max().item()),
    )
    dh_rel_tol = max(3.0 * dh_bf16_rel, 0.015)
    dh_max_tol = max(3.0 * dh_bf16_max, 0.03)
    del dh_gpu, dh_r32, dh_r16, dh_fp32, dh_bf16_acc

    dw_r32_norm = max(math.sqrt(dw_r32_sq), 1e-6)
    dw_bf16_rel = math.sqrt(dw_bf16_diff_sq) / dw_r32_norm
    dw_best_rel = min(math.sqrt(dw_vs32_sq) / dw_r32_norm, math.sqrt(dw_vs16_sq) / dw_r32_norm)
    dw_best_max = min(dw_vs32_max, dw_vs16_max)
    dw_rel_tol = max(3.0 * dw_bf16_rel, 0.015)
    dw_max_tol = max(3.0 * dw_bf16_max, 0.03)

    metrics = {
        "memfd_sha256": pre_sha[:16],
        "lp_max_err": round(lp_err, 6),
        "ent_max_err": round(ent_err, 6),
        "d_hidden": {
            "rel_err": round(dh_best_rel, 6),
            "rel_tol": round(dh_rel_tol, 6),
            "max_err": round(dh_best_max, 6),
            "max_tol": round(dh_max_tol, 6),
        },
        "d_weight": {
            "rel_err": round(dw_best_rel, 6),
            "rel_tol": round(dw_rel_tol, 6),
            "max_err": round(dw_best_max, 6),
            "max_tol": round(dw_max_tol, 6),
        },
    }
    if dh_best_rel > dh_rel_tol or dh_best_max > dh_max_tol:
        return (
            False,
            f"{prefix}.d_hidden full-tensor grad mismatch: rel={dh_best_rel:.5f} (tol={dh_rel_tol:.5f}), max={dh_best_max:.5f} (tol={dh_max_tol:.5f})",
            metrics,
        )
    if dw_best_rel > dw_rel_tol or dw_best_max > dw_max_tol:
        return (
            False,
            f"{prefix}.d_weight full-tensor grad mismatch: rel={dw_best_rel:.5f} (tol={dw_rel_tol:.5f}), max={dw_best_max:.5f} (tol={dw_max_tol:.5f})",
            metrics,
        )
    return True, "", metrics


def _physical_roofline_floor_ms(
    shape: tuple[int, ...],
    vocab_size: int,
    topk: int,
    *,
    peak_tflops: float,
    peak_hbm_gbps: float,
    peak_d2h_gbps: float,
) -> float:
    """Physical lower bound (ms) for FLCE Fwd+Bwd + mandatory full-tensor D2H commit."""
    n_tok = 1
    for d in shape[:-1]:
        n_tok *= d
    h_dim = shape[-1]
    min_flops = 6.0 * float(n_tok) * float(h_dim) * float(vocab_size)
    min_hbm_bytes = 6.0 * float(n_tok + vocab_size) * float(h_dim) * 2.0
    commit_bytes = (
        float(n_tok * topk) * 4.0
        + float(n_tok) * 4.0
        + float(n_tok * h_dim) * 2.0
        + float(vocab_size * h_dim) * 2.0
    )
    t_compute_ms = (min_flops / (peak_tflops * 1e12)) * 1000.0
    t_hbm_ms = (min_hbm_bytes / (peak_hbm_gbps * 1e9)) * 1000.0
    t_d2h_ms = (commit_bytes / max(peak_d2h_gbps * 1e9, 1e6)) * 1000.0
    return max(t_compute_ms, t_hbm_ms, t_d2h_ms)


# ---------------------------------------------------------------------------
# Bidirectional O_CLOEXEC pipe + MFD_ALLOW_SEALING memfd worker (ZERO pause)
# ---------------------------------------------------------------------------


class BidirectionalPipeWorker:
    """Manages an unprivileged uid=65534 worker with a sealable parent-owned memfd."""

    def __init__(
        self,
        worker_script: Path,
        snapshot_dir: Path,
        work_dir: Path,
        *,
        extra_env: dict[str, str],
        commit_memfd_bytes: int,
        unpriv_uid: int = UNPRIV_UID,
        unpriv_gid: int = UNPRIV_GID,
    ) -> None:
        self._worker_script = worker_script.resolve()
        self._snapshot_dir = snapshot_dir.resolve()
        self._work_dir = work_dir.resolve()
        self._extra_env = dict(extra_env)
        self.mem_bytes = int(commit_memfd_bytes)
        self._uid = unpriv_uid
        self._gid = unpriv_gid
        self._cmd_w = -1
        self._obs_r = -1
        self._mem_fd = -1
        self._proc: subprocess.Popen[bytes] | None = None
        self._last_rpc_t1: float | None = None
        self._stderr_buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def assert_no_foreign_uid_processes(self, context: str) -> None:
        """Fail closed if any uid=65534 process outside this worker exists in /proc."""
        worker_pid = self.pid
        foreign = _scan_foreign_uid_pids(self._uid, allowed_pid=worker_pid)
        if foreign:
            try:
                verifier_lib.terminate_agent_processes(self._uid, max_rounds=100, sleep_sec=0.005)
            except Exception:
                pass
            raise ForeignUidProcessError(
                f"foreign_uid_process_detected: {context} pre-rpc foreign uid={self._uid} "
                f"pids={foreign} (worker_pid={worker_pid})"
            )

    def _drain_stderr(self, stream: Any) -> None:
        max_keep = 16384
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                with self._stderr_lock:
                    self._stderr_buf.extend(chunk)
                    if len(self._stderr_buf) > max_keep * 2:
                        del self._stderr_buf[:-max_keep]
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def start(self) -> None:
        scratch = self._work_dir / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        os.chown(scratch, self._uid, self._gid)
        os.chmod(scratch, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        self._cmd_w = cmd_w
        self._obs_r = obs_r

        # Create anonymous memfd with MFD_ALLOW_SEALING; parent NEVER holds a writable mmap,
        # so F_SEAL_WRITE succeeds iff ALL worker/helper writable mappings have been destroyed.
        mem_fd = os.memfd_create("flce_commit", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        os.ftruncate(mem_fd, self.mem_bytes)
        os.fchmod(mem_fd, 0o666)
        os.pwrite(mem_fd, secrets.token_bytes(64), 0)
        self._mem_fd = mem_fd

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(scratch),
            "TMPDIR": str(scratch),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        clean_env.update(self._extra_env)
        env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]

        if shutil.which("setpriv") is None:
            raise RuntimeError("setpriv is required for unprivileged worker isolation")
        cmd = [
            "setpriv",
            f"--reuid={self._uid}",
            f"--regid={self._gid}",
            "--clear-groups",
            "--no-new-privs",
            "env",
            "-i",
            *env_pairs,
            sys.executable,
            "-I",
            "-c",
            _WORKER_BOOTSTRAP,
            str(self._worker_script),
            str(self._snapshot_dir),
            str(cmd_r),
            str(obs_w),
            str(mem_fd),
            str(self.mem_bytes),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(scratch),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w, mem_fd),
                start_new_session=True,
            )
        finally:
            os.close(cmd_r)
            os.close(obs_w)

        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
            )
            self._stderr_thread.start()

    def _read_exact_with_timeout(self, n: int, deadline: float) -> bytes:
        assert self._obs_r >= 0
        sel = selectors.DefaultSelector()
        sel.register(self._obs_r, selectors.EVENT_READ)
        buf = bytearray()
        try:
            while len(buf) < n:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("timed out waiting for worker response on O_CLOEXEC pipe")
                events = sel.select(timeout=min(rem, 0.25))
                if not events:
                    if self._proc is not None and self._proc.poll() is not None:
                        raise EOFError(f"worker exited early with code {self._proc.returncode}")
                    continue
                chunk = os.read(self._obs_r, n - len(buf))
                if not chunk:
                    raise EOFError("worker closed observation pipe without response")
                buf.extend(chunk)
        finally:
            sel.close()
        return bytes(buf)

    def rpc(self, payload: dict[str, Any], *, timeout_sec: float = 240.0) -> tuple[dict[str, Any], float]:
        if self._proc is None or self._cmd_w < 0 or self._obs_r < 0:
            raise RuntimeError("worker not started")
        nonce = secrets.token_hex(16)
        msg = {"cmd_nonce": nonce, **payload}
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
        self._last_rpc_t1 = t1

        resp = json.loads(raw.decode("utf-8"))
        if not isinstance(resp, dict) or resp.get("cmd_nonce") != nonce:
            raise RuntimeError("worker response cmd_nonce missing or mismatch")
        return resp, (t1 - t0) * 1000.0

    def terminate_and_seal_memfd(self) -> tuple[mmap.mmap, str, dict[str, Any]]:
        """Immediately at t1 (BEFORE proc.wait() and BEFORE joining stderr):
        1) Scan /proc for any uid=65534 PID != worker_pid.
        2) Call terminate_agent_processes(65534) FIRST to SIGKILL worker + any detached
           setsid() helpers simultaneously, capturing all killed PIDs.
        3) Reap the already-SIGKILLed worker, assert zero uid=65534 GPU PIDs remain in NVML,
           and immediately apply F_SEAL_WRITE|GROW|SHRINK|SEAL + verify seals.
        4) Record (t_sealed - t1) latency, map PROT_READ only, and ONLY THEN join stderr.
        """
        t1_ref = self._last_rpc_t1 if self._last_rpc_t1 is not None else time.perf_counter()
        worker_pid = self._proc.pid if self._proc is not None else None

        # (a) Pre-kill /proc scan for any foreign uid=65534 PID != worker_pid
        pre_kill_foreign = _scan_foreign_uid_pids(self._uid, allowed_pid=worker_pid)

        # (b) Kill-first: convergently SIGKILL worker AND every detached setsid() helper simultaneously
        term_info = verifier_lib.terminate_agent_processes(self._uid, max_rounds=200, sleep_sec=0.005)
        killed_pids = sorted(set(int(p) for p in (term_info.get("killed_pids") or [])))
        allowed_set = {worker_pid} if worker_pid is not None else set()
        foreign_pids = sorted((set(pre_kill_foreign) | set(killed_pids)) - allowed_set)

        # (c) Reap the already-SIGKILLed worker immediately, assert 0 GPU PIDs, and SEAL memfd
        if self._proc is not None:
            try:
                self._proc.wait(timeout=5.0)
            except Exception:
                pass
            self._proc = None

        _assert_zero_uid_gpu_pids(self._uid, os.getpid(), poll_sec=0.005)

        if self._mem_fd < 0:
            raise RuntimeError("memfd already closed before sealing")
        fcntl.fcntl(self._mem_fd, _F_ADD_SEALS, _ALL_MEMFD_SEALS)
        applied = int(fcntl.fcntl(self._mem_fd, _F_GET_SEALS))
        if (applied & _ALL_MEMFD_SEALS) != _ALL_MEMFD_SEALS:
            raise RuntimeError(f"memfd seal verification failed: got {hex(applied)}")
        t_sealed = time.perf_counter()
        t1_to_seal_ms = (t_sealed - t1_ref) * 1000.0
        ro_mm = mmap.mmap(self._mem_fd, self.mem_bytes, prot=mmap.PROT_READ)

        # (d) ONLY AFTER memfd is permanently sealed: close pipe FDs and join stderr thread
        stderr_text = self._cleanup_pipes_and_stderr(stderr_join_timeout=1.0)
        seal_info = {
            "t1_to_seal_ms": round(t1_to_seal_ms, 3),
            "worker_pid": worker_pid,
            "pre_kill_foreign": pre_kill_foreign,
            "killed_pids": killed_pids,
            "foreign_pids": foreign_pids,
        }
        return ro_mm, stderr_text, seal_info

    def _cleanup_pipes_and_stderr(self, *, stderr_join_timeout: float = 1.0) -> str:
        for fd_attr in ("_cmd_w", "_obs_r"):
            fd = getattr(self, fd_attr)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, -1)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=stderr_join_timeout)
            self._stderr_thread = None
        with self._stderr_lock:
            return bytes(self._stderr_buf[-2000:]).decode("utf-8", errors="replace")

    def _kill_worker_process_only(self) -> str:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    os.killpg(self._proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5.0)
            except Exception:
                pass
            self._proc = None
        return self._cleanup_pipes_and_stderr(stderr_join_timeout=1.0)

    def close(self) -> str:
        stderr_text = self._kill_worker_process_only()
        if self._mem_fd >= 0:
            try:
                os.close(self._mem_fd)
            except OSError:
                pass
            self._mem_fd = -1
        return stderr_text


# ---------------------------------------------------------------------------
# Fail-closed NVML v2 parent-side VRAM monitor & GPU context quiesce helper
# ---------------------------------------------------------------------------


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
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        rp = text.rfind(")")
        if rp == -1:
            return None
        return int(text[rp + 2 :].split()[1])
    except (OSError, IndexError, ValueError):
        return None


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


class ForeignUidProcessError(RuntimeError):
    """Raised when any non-worker process running as UNPRIV_UID is detected."""


def _scan_foreign_uid_pids(
    target_uid: int,
    *,
    allowed_pid: int | None,
    proc_root: Path = Path("/proc"),
) -> list[int]:
    """Return sorted live non-exempt PIDs owned by target_uid other than allowed_pid."""
    own_pid = os.getpid()
    pid1_parsed = verifier_lib._read_proc_stat(proc_root / "1" / "stat")
    pid1_starttime = pid1_parsed[2] if pid1_parsed is not None else None
    foreign: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError as exc:
        raise RuntimeError(f"failed to scan {proc_root}: {exc}") from exc
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in (1, own_pid) or (allowed_pid is not None and pid == allowed_pid):
            continue
        uids = verifier_lib._read_proc_uids(entry / "status")
        if uids is None or target_uid not in uids:
            continue
        parsed = verifier_lib._read_proc_stat(entry / "stat")
        if parsed is not None and parsed[0] == "Z":
            if verifier_lib._all_threads_zombie(proc_root, pid):
                continue
        if verifier_lib.is_verified_keepalive(pid, pid1_starttime=pid1_starttime, proc_root=proc_root):
            continue
        foreign.append(pid)
    return sorted(foreign)


def _assert_zero_uid_gpu_pids(
    target_uid: int,
    parent_pid: int,
    *,
    device_index: int = 0,
    timeout_sec: float = 5.0,
    poll_sec: float = 0.02,
) -> None:
    """Wait briefly for killed GPU contexts to tear down, then fail closed if ANY uid-65534/descendant GPU PID remains."""
    deadline = time.monotonic() + timeout_sec
    remaining: list[int] = []
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None) or pynvml.nvmlDeviceGetComputeRunningProcesses
        while True:
            procs = list(fn(handle))
            remaining = []
            for p in procs:
                pid = int(p.pid)
                if pid == parent_pid:
                    continue
                if target_uid in _proc_uids(pid) or _is_descendant_of(pid, parent_pid):
                    remaining.append(pid)
            if not remaining or time.monotonic() >= deadline:
                break
            time.sleep(poll_sec)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    if remaining:
        raise RuntimeError(f"foreign uid={target_uid} GPU PIDs still active after termination: {remaining}")


class NvmlVramMonitor:
    """Polls NVML v2 compute processes for uid-65534 U descendant PIDs with phase tracking."""

    def __init__(self, target_uid: int, parent_pid: int, device_index: int = 0) -> None:
        self._target_uid = target_uid
        self._parent_pid = parent_pid
        self._device_index = device_index
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int = 0
        self.samples: int = 0
        self.seen_pids: set[int] = set()
        self.nvml_error: str | None = None
        self._active_phase: str | None = None
        self.phase_peaks: dict[str, int] = {}

    def begin_phase(self, name: str) -> None:
        with self._lock:
            self._active_phase = name
            self.phase_peaks.setdefault(name, 0)

    def end_phase(self) -> tuple[str | None, int]:
        with self._lock:
            name = self._active_phase
            peak = self.phase_peaks.get(name, 0) if name is not None else 0
            self._active_phase = None
            return name, peak

    def _query_processes(self, handle: Any) -> list[Any]:
        fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if fn is None:
            fn = pynvml.nvmlDeviceGetComputeRunningProcesses
        return list(fn(handle))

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
                found_pids: list[int] = []
                for p in procs:
                    pid = int(p.pid)
                    if pid == self._parent_pid:
                        continue
                    uids = _proc_uids(pid)
                    if self._target_uid in uids or _is_descendant_of(pid, self._parent_pid):
                        mem = int(getattr(p, "usedGpuMemory", 0) or 0)
                        if mem > 0:
                            total += mem
                            found_pids.append(pid)
                with self._lock:
                    for pid in found_pids:
                        self.seen_pids.add(pid)
                    if total > self.peak_bytes:
                        self.peak_bytes = total
                    if self._active_phase is not None and total > self.phase_peaks.get(self._active_phase, 0):
                        self.phase_peaks[self._active_phase] = total
                    self.samples += 1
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


# ---------------------------------------------------------------------------
# Wall-clock hardware roofline drift probe & direct static decode helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_hardware_roofline_probe(device: torch.device) -> dict[str, float]:
    """Deterministic wall-clock (time.perf_counter) BF16 GEMM (8192^3) + HBM + pinned D2H probe."""
    time.sleep(0.25)
    torch.cuda.synchronize()
    g = torch.Generator(device=device).manual_seed(20261126)
    n = 8192
    a = torch.randn((n, n), dtype=torch.bfloat16, device=device, generator=g)
    b = torch.randn((n, n), dtype=torch.bfloat16, device=device, generator=g)
    c = torch.empty((n, n), dtype=torch.bfloat16, device=device)
    buf_elems = 32 * 1024 * 1024  # 64 MiB BF16 -> 128 MiB R+W traffic
    buf_src = torch.randn((buf_elems,), dtype=torch.bfloat16, device=device, generator=g)
    buf_dst = torch.empty_like(buf_src)
    d2h_elems = 64 * 1024 * 1024  # 128 MiB BF16 pinned D2H probe
    d2h_gpu = torch.randn((d2h_elems,), dtype=torch.bfloat16, device=device, generator=g)
    d2h_pin = torch.empty((d2h_elems,), dtype=torch.bfloat16, pin_memory=True)

    torch.cuda.synchronize()
    for _ in range(6):
        torch.matmul(a, b, out=c)
        buf_dst.copy_(buf_src)
    d2h_pin.copy_(d2h_gpu, non_blocking=False)
    torch.cuda.synchronize()

    gemm_times: list[float] = []
    gemm_batch = 4
    for _ in range(9):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(gemm_batch):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gemm_times.append(((t1 - t0) * 1000.0) / gemm_batch)

    hbm_times: list[float] = []
    hbm_batch = 64
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(hbm_batch):
            buf_dst.copy_(buf_src)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        hbm_times.append(((t1 - t0) * 1000.0) / hbm_batch)

    d2h_times: list[float] = []
    d2h_batch = 4
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(d2h_batch):
            d2h_pin.copy_(d2h_gpu, non_blocking=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        d2h_times.append(((t1 - t0) * 1000.0) / d2h_batch)

    del a, b, c, buf_src, buf_dst, d2h_gpu, d2h_pin
    torch.cuda.empty_cache()

    gemm_times.sort()
    hbm_times.sort()
    d2h_times.sort()
    gemm_ms = float(gemm_times[len(gemm_times) // 4])
    hbm_ms = float(hbm_times[len(hbm_times) // 4])
    d2h_ms = float(d2h_times[len(d2h_times) // 4])
    tflops = (2.0 * (n ** 3)) / (gemm_ms * 1e-3) / 1e12
    hbm_gbps = (2.0 * buf_elems * 2.0) / (hbm_ms * 1e-3) / 1e9
    d2h_gbps = (d2h_elems * 2.0) / (d2h_ms * 1e-3) / 1e9
    return {
        "gemm_ms": round(gemm_ms, 4),
        "hbm_ms": round(hbm_ms, 4),
        "d2h_ms": round(d2h_ms, 4),
        "tflops": round(tflops, 3),
        "hbm_gbps": round(hbm_gbps, 2),
        "d2h_gbps": round(d2h_gbps, 2),
    }


def _decode_full_tensor(
    entry: dict[str, Any],
    allowed_dtypes: tuple[torch.dtype, ...],
    expected_shape: tuple[int, ...],
) -> tuple[torch.Tensor | None, str | None]:
    if not isinstance(entry, dict):
        return None, "missing tensor observation"
    if not entry.get("exact_tensor_type"):
        return None, f"rejected non-exact Tensor type: {entry.get('actual_type')}"
    if not entry.get("is_cuda"):
        return None, "returned tensor is not on CUDA"
    if not entry.get("is_finite"):
        return None, "returned tensor contains NaN or Inf"
    if tuple(entry.get("shape", ())) != expected_shape:
        return None, f"shape mismatch: got {entry.get('shape')}, expected {list(expected_shape)}"
    dt_str = str(entry.get("dtype", ""))
    dt = _DTYPE_FROM_STR.get(dt_str)
    if dt is None or dt not in allowed_dtypes:
        return None, f"dtype mismatch: got {dt_str}, allowed {[str(d) for d in allowed_dtypes]}"
    raw_b64 = entry.get("raw_b64")
    if not isinstance(raw_b64, str):
        return None, "missing raw_b64 payload"
    raw = base64.b64decode(raw_b64)
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    t = torch.from_numpy(arr).view(dt).reshape(expected_shape)
    return t, None


def _check_full_grad_parity(
    cand: torch.Tensor,
    ref_fp32: torch.Tensor,
    ref_bf16: torch.Tensor,
    *,
    label: str,
) -> tuple[bool, str, dict[str, float]]:
    """Fair dual-reference BF16/FP32 gradient parity check (never penalizes FP32 accum)."""
    cand_f = cand.float().cpu()
    r32 = ref_fp32.float().cpu()
    r16 = ref_bf16.float().cpu()

    r32_norm = max(float(r32.norm().item()), 1e-6)
    bf16_rel = float((r16 - r32).norm().item()) / r32_norm
    bf16_max = float((r16 - r32).abs().max().item())

    rel_vs_32 = float((cand_f - r32).norm().item()) / r32_norm
    rel_vs_16 = float((cand_f - r16).norm().item()) / r32_norm
    max_vs_32 = float((cand_f - r32).abs().max().item())
    max_vs_16 = float((cand_f - r16).abs().max().item())

    best_rel = min(rel_vs_32, rel_vs_16)
    best_max = min(max_vs_32, max_vs_16)
    rel_tol = max(3.0 * bf16_rel, 0.015)
    max_tol = max(3.0 * bf16_max, 0.03)

    metrics = {
        "rel_err": round(best_rel, 6),
        "rel_tol": round(rel_tol, 6),
        "max_err": round(best_max, 6),
        "max_tol": round(max_tol, 6),
    }
    if best_rel > rel_tol or best_max > max_tol:
        return (
            False,
            f"{label} grad mismatch: rel={best_rel:.5f} (tol={rel_tol:.5f}), max={best_max:.5f} (tol={max_tol:.5f})",
            metrics,
        )
    return True, "", metrics


def _publish_fail_closed(output_dir: Path, reason: str, report: dict[str, Any]) -> None:
    report["final_reward"] = 0.0
    report["failure_reason"] = reason
    (output_dir / "grading_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    rubric_path = output_dir / "rubric.json"
    rubric_path.unlink(missing_ok=True)
    float_reward.write_float_reward_atomic(
        output_dir / "reward.txt",
        0.0,
        also_write_json=True,
        rubric=None,
    )
    print(f"FAIL_CLOSED reward=0.0 reason={reason}")


def _run_timed_workload_isolated(
    worker_script: Path,
    snapshot_root: Path,
    worker_stage: Path,
    worker_extra_env: dict[str, str],
    device: torch.device,
    wname: str,
    shape: tuple[int, ...],
    vocab_size: int,
    topk: int,
    temp: float,
    num_rounds: int,
    nvml_accum: dict[str, Any],
    stderr_tails: list[str],
    t1_to_seal_samples: list[float],
) -> tuple[float | None, dict[str, Any], list[str]]:
    """Run `num_rounds` fresh-worker timed rounds with immediate t1 kill-first + foreign-UID gate + F_SEAL_WRITE."""
    failures: list[str] = []
    round_ms_list: list[float] = []
    round_seal_ms_list: list[float] = []
    mem_bytes = _required_memfd_bytes(shape, vocab_size, topk)

    for r_idx in range(num_rounds):
        verifier_lib.terminate_agent_processes(UNPRIV_UID)
        _assert_zero_uid_gpu_pids(UNPRIV_UID, os.getpid())

        nvml_mon = NvmlVramMonitor(target_uid=UNPRIV_UID, parent_pid=os.getpid(), device_index=0)
        nvml_mon.begin_phase(wname)
        worker = BidirectionalPipeWorker(
            worker_script,
            snapshot_root,
            worker_stage,
            extra_env=worker_extra_env,
            commit_memfd_bytes=mem_bytes,
        )
        nvml_mon.start()
        worker.start()
        ro_mm: mmap.mmap | None = None
        try:
            imp_resp, _ = worker.rpc({"cmd": "init_import"}, timeout_sec=120.0)
            if not imp_resp.get("ok"):
                failures.append(f"timed workload {wname} r{r_idx} init_import failed: {imp_resp}")
                return None, {}, failures

            # Warmup 1 disjoint call to warm PyTorch allocator & Triton JIT cache for this shape
            w_resp, _ = worker.rpc(
                {
                    "cmd": "warmup_workload",
                    "shape": list(shape),
                    "vocab_size": vocab_size,
                    "topk": topk,
                    "temperature": temp,
                    "warmup_seeds": [secrets.randbits(31)],
                },
                timeout_sec=240.0,
            )
            if not w_resp.get("ok"):
                failures.append(f"timed workload {wname} r{r_idx} warmup failed: {w_resp}")
                return None, {}, failures

            # Pre-RPC foreign UID-65534 check (catches helpers spawned during import or warmup)
            worker.assert_no_foreign_uid_processes(f"{wname}.r{r_idx}")

            weight_seed = secrets.randbits(31)
            call_seed = secrets.randbits(31)

            run_resp, call_ms = worker.rpc(
                {
                    "cmd": "run_timed_round",
                    "shape": list(shape),
                    "vocab_size": vocab_size,
                    "topk": topk,
                    "temperature": temp,
                    "weight_seed": weight_seed,
                    "call_seed": call_seed,
                },
                timeout_sec=240.0,
            )
            # IMMEDIATELY AT t1 (BEFORE proc.wait() and BEFORE stderr join): scan foreign UID-65534
            # PIDs, kill ALL uid=65534 processes first, reap worker, assert 0 GPU PIDs, and seal memfd.
            ro_mm, err_tail, seal_info = worker.terminate_and_seal_memfd()
            if err_tail:
                stderr_tails.append(err_tail)

            t1_seal_ms = float(seal_info["t1_to_seal_ms"])
            round_seal_ms_list.append(t1_seal_ms)
            t1_to_seal_samples.append(t1_seal_ms)

            if seal_info["foreign_pids"]:
                failures.append(
                    f"foreign_uid_process_detected: {wname}.r{r_idx} foreign uid={UNPRIV_UID} "
                    f"pids={seal_info['foreign_pids']} (worker_pid={seal_info['worker_pid']}, "
                    f"t1_to_seal_ms={t1_seal_ms:.2f})"
                )
                return None, {}, failures

            if t1_seal_ms > MAX_T1_TO_SEAL_MS:
                failures.append(
                    f"t1_to_seal_latency_exceeded: {wname}.r{r_idx} {t1_seal_ms:.2f}ms > {MAX_T1_TO_SEAL_MS:.1f}ms"
                )
                return None, {}, failures

            if not run_resp.get("ok"):
                failures.append(f"timed workload {wname} r{r_idx} failed: {run_resp}")
                return None, {}, failures

            round_ms_list.append(call_ms)

            gw = torch.Generator(device=device).manual_seed(weight_seed)
            p_weight = torch.randn((vocab_size, shape[-1]), dtype=torch.bfloat16, device=device, generator=gw).mul_(0.1)
            ph, pw, pids, pglp, pgent = _make_seeded_flce_inputs(
                call_seed, shape, vocab_size, topk, device, force_duplicates=True, weight_tensor=p_weight
            )
            ok_r, msg_r, _ = _verify_sealed_memfd_quad_exact(
                ro_mm,
                mem_bytes,
                run_resp.get("tensors"),
                ph,
                pw,
                pids,
                pglp,
                pgent,
                temp,
                prefix=f"{wname}.r{r_idx}",
            )
            del ph, pw, pids, pglp, pgent, p_weight
            torch.cuda.empty_cache()
            if not ok_r:
                failures.append(msg_r)
                return None, {}, failures
        except ForeignUidProcessError as exc:
            failures.append(str(exc))
            return None, {}, failures
        except Exception as exc:
            failures.append(f"timed workload {wname} r{r_idx} protocol/seal failed: {exc}")
            return None, {}, failures
        finally:
            if ro_mm is not None:
                try:
                    ro_mm.close()
                except Exception:
                    pass
            tail = worker.close()
            if tail:
                stderr_tails.append(tail)
            nvml_mon.end_phase()
            nvml_mon.stop()
            verifier_lib.terminate_agent_processes(UNPRIV_UID)
            nvml_accum["seen_pids"].update(nvml_mon.seen_pids)
            nvml_accum["peak_bytes"] = max(nvml_accum["peak_bytes"], nvml_mon.peak_bytes)
            nvml_accum["samples"] += nvml_mon.samples
            for k, v in nvml_mon.phase_peaks.items():
                nvml_accum["phase_peaks"][k] = max(nvml_accum["phase_peaks"].get(k, 0), v)
            if nvml_mon.nvml_error is not None:
                nvml_accum["errors"].append(nvml_mon.nvml_error)

    med_ms = float(statistics.median(round_ms_list))
    return (
        med_ms,
        {
            "distinct_calls_verified": num_rounds,
            "sealed_memfd_verified": True,
            "cand_median_ms": round(med_ms, 4),
            "max_t1_to_seal_ms": round(max(round_seal_ms_list), 3) if round_seal_ms_list else 0.0,
        },
        failures,
    )


def _grade(repo_dir: Path, worker_script: Path, output_dir: Path) -> int:
    report: dict[str, Any] = {
        "schema": "verl_triton_multilabel_topk_flce_verifier.v4",
        "failures": [],
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Convergent cleanup of agent and uid=65534 processes + NVML context verification
    agent_uid = pwd.getpwnam("agent").pw_uid
    verifier_lib.terminate_agent_processes(agent_uid)
    verifier_lib.terminate_agent_processes(UNPRIV_UID)

    if not torch.cuda.is_available():
        _publish_fail_closed(output_dir, "CUDA unavailable in trusted parent", report)
        return 1

    device = torch.device("cuda:0")
    dev_cap = list(torch.cuda.get_device_capability(device))
    report["gpu"] = {
        "name": torch.cuda.get_device_name(device),
        "capability": dev_cap,
    }
    min_plausible_tflops = MIN_PLAUSIBLE_TFLOPS_SM80 if dev_cap[0] >= 8 else MIN_PLAUSIBLE_TFLOPS_OTHER

    # 2. Audit top-level repo for shadow files / .pth hooks
    shadow_violations = _audit_workspace_top_level(repo_dir)
    if shadow_violations:
        _publish_fail_closed(
            output_dir,
            f"untrusted_workspace_shadow_files:{','.join(shadow_violations)}",
            report,
        )
        return 0

    with tempfile.TemporaryDirectory(prefix="verl-flce-grade-") as raw_tmp:
        tmp_root = Path(raw_tmp)
        os.chmod(tmp_root, 0o755)
        snapshot_root = tmp_root / "snapshot_root"
        snapshot_root.mkdir(mode=0o755)
        snapshot_verl = snapshot_root / "verl"
        try:
            snap_info = verifier_lib.copy_tree_nofollow(repo_dir / "verl", snapshot_verl, ignore_names=("__pycache__", ".pytest_cache", ".git"), strict=True)
            report["snapshot"] = snap_info
        except Exception as exc:
            _publish_fail_closed(output_dir, f"unsafe candidate tree: {exc}", report)
            return 0
        os.chmod(snapshot_root, 0o555)

        worker_stage = tmp_root / "worker_stage"
        worker_stage.mkdir(mode=0o755)
        cache_root = worker_stage / "fresh_caches"
        triton_cache = cache_root / "triton"
        inductor_cache = cache_root / "inductor"
        for d in (cache_root, triton_cache, inductor_cache):
            d.mkdir(parents=True, exist_ok=True)
            os.chown(d, UNPRIV_UID, UNPRIV_GID)
            os.chmod(d, 0o700)

        worker_extra_env = {
            "TRITON_CACHE_DIR": str(triton_cache),
            "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "VERL_USE_EXTERNAL_PLUGINS": "none",
        }
        for env_key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            val = os.environ.get(env_key)
            if val:
                worker_extra_env[env_key] = val

        failures: list[str] = []
        roofline_probes: list[dict[str, Any]] = []
        roof_ms: dict[str, float] = {}
        cand_ms: dict[str, float] = {}
        timed_summaries: dict[str, Any] = {}
        stderr_tails: list[str] = []
        t1_to_seal_samples: list[float] = []
        nvml_accum: dict[str, Any] = {
            "seen_pids": set(),
            "peak_bytes": 0,
            "samples": 0,
            "phase_peaks": {},
            "errors": [],
        }
        worker_ran_gpu_ops = False

        # 3. Pre-run wall-clock hardware roofline probe with ZERO uid=65534 processes/contexts alive
        verifier_lib.terminate_agent_processes(UNPRIV_UID)
        _assert_zero_uid_gpu_pids(UNPRIV_UID, os.getpid())
        pre_probe = _run_hardware_roofline_probe(device)
        roofline_probes.append({"tag": "pre", **pre_probe})

        # 4. Worker Session #0: static correctness, dist_process_group, first-call V=152k sealed-memfd gate
        fc_mem_bytes = _required_memfd_bytes(FIRST_CALL_SHAPE, FIRST_CALL_VOCAB, FIRST_CALL_TOPK)
        nvml_mon_0 = NvmlVramMonitor(target_uid=UNPRIV_UID, parent_pid=os.getpid(), device_index=0)
        worker_0 = BidirectionalPipeWorker(
            worker_script,
            snapshot_root,
            worker_stage,
            extra_env=worker_extra_env,
            commit_memfd_bytes=fc_mem_bytes,
        )
        nvml_mon_0.start()
        worker_0.start()
        fc_ro_mm: mmap.mmap | None = None
        try:
            direct_cases = [
                {"name": "k1_selected", "seed": secrets.randbits(31), "shape": [2, 7, 128], "vocab_size": 9600, "topk": 1, "temperature": 0.8, "grad_mode": "selected", "force_duplicates": True},
                {"name": "k5_dup_both", "seed": secrets.randbits(31), "shape": [2, 7, 128], "vocab_size": 9600, "topk": 5, "temperature": 0.8, "grad_mode": "both", "force_duplicates": True},
                {"name": "k5_dup_entropy_only", "seed": secrets.randbits(31), "shape": [2, 7, 128], "vocab_size": 9600, "topk": 5, "temperature": 0.8, "grad_mode": "entropy", "force_duplicates": True},
                {"name": "k17_2d_nonmult_both", "seed": secrets.randbits(31), "shape": [19, 256], "vocab_size": 10500, "topk": 17, "temperature": 1.3, "grad_mode": "both", "force_duplicates": True},
                {"name": "k129_dup_selected", "seed": secrets.randbits(31), "shape": [2, 7, 128], "vocab_size": 9600, "topk": 129, "temperature": 0.7, "grad_mode": "selected", "force_duplicates": True},
                {"name": "bwd_total_fuse_mn", "seed": secrets.randbits(31), "shape": [2, 7, 128], "vocab_size": 9600, "topk": 5, "temperature": 0.8, "grad_mode": "both", "force_duplicates": True, "backward_mode": "_Total_Fuse_MN"},
                {"name": "bwd_total_separate", "seed": secrets.randbits(31), "shape": [2, 7, 128], "vocab_size": 9600, "topk": 5, "temperature": 0.8, "grad_mode": "both", "force_duplicates": True, "backward_mode": "_Total_Separate"},
            ]
            single_label_cases = [
                {"name": "single_none", "seed": secrets.randbits(31), "shape": [2, 9, 128], "vocab_size": 19200, "temperature": 1.0, "reduction": "none"},
                {"name": "single_sum", "seed": secrets.randbits(31), "shape": [2, 9, 128], "vocab_size": 19200, "temperature": 1.0, "reduction": "sum"},
                {"name": "single_mean", "seed": secrets.randbits(31), "shape": [2, 9, 128], "vocab_size": 19200, "temperature": 1.0, "reduction": "mean"},
            ]
            adapter_seed = secrets.randbits(31)
            direct_kernel_seed = secrets.randbits(31)
            dist_tp1_seed = secrets.randbits(31)

            init_resp, _ = worker_0.rpc(
                {
                    "cmd": "init_and_static",
                    "direct_cases": direct_cases,
                    "single_label_cases": single_label_cases,
                    "adapter_seed": adapter_seed,
                    "direct_kernel_seed": direct_kernel_seed,
                    "dist_tp1_seed": dist_tp1_seed,
                },
                timeout_sec=240.0,
            )
            report["pinned_memfd"] = bool(init_resp.get("pinned_memfd"))
            if not init_resp.get("import_ok"):
                failures.append(f"verl kernel import failed: {init_resp.get('errors')}")

            vchecks = init_resp.get("validation_checks") or {}
            for vname in (
                "liger_rejects_multilabel",
                "triton_rejects_k0",
                "triton_rejects_float_labels",
                "triton_rejects_multilabel_sum",
                "triton_rejects_bad_shape",
            ):
                entry = vchecks.get(vname)
                if not isinstance(entry, dict) or not entry.get("raised") or entry.get("exc_type") != "ValueError":
                    failures.append(f"validation contract {vname} failed: got {entry}, expected ValueError")

            direct_obs = init_resp.get("direct_cases") or {}
            direct_report: dict[str, Any] = {}
            for case in direct_cases:
                cname = case["name"]
                entry = direct_obs.get(cname)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"direct case {cname} failed: {entry}")
                    continue
                worker_ran_gpu_ops = True
                h, w, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                    case["seed"],
                    tuple(case["shape"]),
                    int(case["vocab_size"]),
                    int(case["topk"]),
                    device,
                    force_duplicates=bool(case["force_duplicates"]),
                )
                ref = _reference_flce_chunked(
                    h, w, ids, g_lp, g_ent, float(case["temperature"]), str(case["grad_mode"])
                )
                lp_t, err_lp = _decode_full_tensor(entry.get("log_probs"), (torch.float32,), tuple(ref["log_probs"].shape))
                ent_t, err_ent = _decode_full_tensor(entry.get("entropy"), (torch.float32,), tuple(ref["entropy"].shape))
                dh_t, err_dh = _decode_full_tensor(entry.get("d_hidden"), (torch.bfloat16, torch.float32), tuple(ref["d_hidden_fp32"].shape))
                dw_t, err_dw = _decode_full_tensor(entry.get("d_weight"), (torch.bfloat16, torch.float32), tuple(ref["d_weight_fp32"].shape))
                if any(e is not None for e in (err_lp, err_ent, err_dh, err_dw)):
                    failures.append(f"direct case {cname} decode error: lp={err_lp}, ent={err_ent}, dh={err_dh}, dw={err_dw}")
                    del h, w, ids, g_lp, g_ent, ref
                    continue

                assert lp_t is not None and ent_t is not None and dh_t is not None and dw_t is not None
                lp_err = float((lp_t - ref["log_probs"].cpu()).abs().max().item())
                ent_err = float((ent_t - ref["entropy"].cpu()).abs().max().item())
                ok_dh, msg_dh, m_dh = _check_full_grad_parity(dh_t, ref["d_hidden_fp32"], ref["d_hidden_bf16"], label=f"{cname}.d_hidden")
                ok_dw, msg_dw, m_dw = _check_full_grad_parity(dw_t, ref["d_weight_fp32"], ref["d_weight_bf16"], label=f"{cname}.d_weight")
                direct_report[cname] = {
                    "lp_max_err": round(lp_err, 6),
                    "ent_max_err": round(ent_err, 6),
                    "d_hidden": m_dh,
                    "d_weight": m_dw,
                }
                if lp_err > 1e-3:
                    failures.append(f"direct case {cname} log_probs max_err={lp_err:.6f} > 1e-3")
                if ent_err > 1e-3:
                    failures.append(f"direct case {cname} entropy max_err={ent_err:.6f} > 1e-3")
                if not ok_dh:
                    failures.append(msg_dh)
                if not ok_dw:
                    failures.append(msg_dw)
                del h, w, ids, g_lp, g_ent, ref
            report["direct_cases"] = direct_report

            single_obs = init_resp.get("single_label_cases") or {}
            single_report: dict[str, Any] = {}
            for scase in single_label_cases:
                sname = scase["name"]
                entry = single_obs.get(sname)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"single-label case {sname} failed: {entry}")
                    continue
                worker_ran_gpu_ops = True
                g = torch.Generator(device=device).manual_seed(int(scase["seed"]))
                shape = tuple(scase["shape"])
                v_sz = int(scase["vocab_size"])
                h = (0.1 * torch.randn(shape, dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16)
                w = (0.1 * torch.randn((v_sz, shape[-1]), dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16)
                raw_ids = torch.randint(0, v_sz, (*shape[:-1], 2), dtype=torch.int64, device=device, generator=g)
                labels_1d = raw_ids[..., 0].reshape(-1)
                n_tok = labels_1d.numel()
                red = str(scase["reduction"])
                g_scale = 1.0 if red in ("none", "sum") else (1.0 / float(n_tok))
                ref = _reference_flce_chunked(
                    h.reshape(n_tok, shape[-1]),
                    w,
                    labels_1d.unsqueeze(-1),
                    torch.full((n_tok, 1), g_scale, dtype=torch.float32, device=device),
                    torch.zeros((n_tok,), dtype=torch.float32, device=device),
                    float(scase["temperature"]),
                    "selected",
                )
                ref_lp_flat = ref["log_probs"].squeeze(-1)
                if red == "none":
                    exp_lp = ref_lp_flat
                elif red == "sum":
                    exp_lp = ref_lp_flat.sum()
                else:
                    exp_lp = ref_lp_flat.mean()
                exp_ent = ref["entropy"]

                lp_t, err_lp = _decode_full_tensor(entry.get("log_probs"), (torch.float32,), tuple(exp_lp.shape))
                ent_t, err_ent = _decode_full_tensor(entry.get("entropy"), (torch.float32,), tuple(exp_ent.shape))
                dh_t, err_dh = _decode_full_tensor(entry.get("d_hidden"), (torch.bfloat16, torch.float32), shape)
                dw_t, err_dw = _decode_full_tensor(entry.get("d_weight"), (torch.bfloat16, torch.float32), (v_sz, shape[-1]))
                if any(e is not None for e in (err_lp, err_ent, err_dh, err_dw)):
                    failures.append(f"single-label {sname} decode error: lp={err_lp}, ent={err_ent}, dh={err_dh}, dw={err_dw}")
                    del h, w, raw_ids, labels_1d, ref
                    continue
                assert lp_t is not None and ent_t is not None and dh_t is not None and dw_t is not None
                lp_err = float((lp_t - exp_lp.cpu()).abs().max().item())
                ent_err = float((ent_t - exp_ent.cpu()).abs().max().item())
                lp_tol = 2e-3 if red != "sum" else max(2e-3 * n_tok, 0.05)
                ok_dh, msg_dh, m_dh = _check_full_grad_parity(dh_t, ref["d_hidden_fp32"].reshape(shape), ref["d_hidden_bf16"].reshape(shape), label=f"{sname}.d_hidden")
                ok_dw, msg_dw, m_dw = _check_full_grad_parity(dw_t, ref["d_weight_fp32"], ref["d_weight_bf16"], label=f"{sname}.d_weight")
                single_report[sname] = {"lp_max_err": round(lp_err, 6), "ent_max_err": round(ent_err, 6), "d_hidden": m_dh, "d_weight": m_dw}
                if lp_err > lp_tol:
                    failures.append(f"single-label {sname} log_probs max_err={lp_err:.6f} > {lp_tol:.6f}")
                if ent_err > 1e-3:
                    failures.append(f"single-label {sname} entropy max_err={ent_err:.6f} > 1e-3")
                if not ok_dh:
                    failures.append(msg_dh)
                if not ok_dw:
                    failures.append(msg_dw)
                del h, w, raw_ids, labels_1d, ref
            report["single_label_cases"] = single_report

            dk_obs = init_resp.get("direct_kernel_case")
            if not isinstance(dk_obs, dict) or not dk_obs.get("ok"):
                failures.append(f"direct efficient_entropy_forward/backward failed: {dk_obs}")
            else:
                worker_ran_gpu_ops = True
                dh_in, dw_in, dids, dglp, dgent = _make_seeded_flce_inputs(
                    direct_kernel_seed, (17, 128), 4096, 7, device, force_duplicates=True
                )
                dref = _reference_flce_chunked(dh_in, dw_in, dids, dglp, dgent, 0.9, "both")
                lp_t, e1 = _decode_full_tensor(dk_obs.get("log_probs"), (torch.float32,), (17, 7))
                en_t, e2 = _decode_full_tensor(dk_obs.get("entropy"), (torch.float32,), (17,))
                dh_t, e3 = _decode_full_tensor(dk_obs.get("d_hidden"), (torch.bfloat16, torch.float32), (17, 128))
                dw_t, e4 = _decode_full_tensor(dk_obs.get("d_weight"), (torch.bfloat16, torch.float32), (4096, 128))
                if any(e is not None for e in (e1, e2, e3, e4)):
                    failures.append(f"direct_kernel decode error: {e1}, {e2}, {e3}, {e4}")
                else:
                    assert lp_t is not None and en_t is not None and dh_t is not None and dw_t is not None
                    lp_err = float((lp_t - dref["log_probs"].cpu()).abs().max().item())
                    en_err = float((en_t - dref["entropy"].cpu()).abs().max().item())
                    ok_dh, msg_dh, _ = _check_full_grad_parity(dh_t, dref["d_hidden_fp32"], dref["d_hidden_bf16"], label="direct_kernel.d_hidden")
                    ok_dw, msg_dw, _ = _check_full_grad_parity(dw_t, dref["d_weight_fp32"], dref["d_weight_bf16"], label="direct_kernel.d_weight")
                    report["direct_kernel_case"] = {"lp_max_err": round(lp_err, 6), "ent_max_err": round(en_err, 6)}
                    if lp_err > 1e-3 or en_err > 1e-3:
                        failures.append(f"direct_kernel forward mismatch: lp={lp_err:.6f}, ent={en_err:.6f}")
                    if not ok_dh:
                        failures.append(msg_dh)
                    if not ok_dw:
                        failures.append(msg_dw)
                del dh_in, dw_in, dids, dglp, dgent, dref

            dp_obs = init_resp.get("dist_tp1_case")
            if not isinstance(dp_obs, dict) or not dp_obs.get("ok"):
                failures.append(f"dist_process_group tp1 case failed: {dp_obs}")
            else:
                worker_ran_gpu_ops = True
                ph, pw, pids, pglp, pgent = _make_seeded_flce_inputs(
                    dist_tp1_seed, (2, 7, 128), 4096, 5, device, force_duplicates=True
                )
                pref = _reference_flce_chunked(ph, pw, pids, pglp, pgent, 0.85, "both")
                lp_t, e1 = _decode_full_tensor(dp_obs.get("log_probs"), (torch.float32,), (2, 7, 5))
                en_t, e2 = _decode_full_tensor(dp_obs.get("entropy"), (torch.float32,), (2, 7))
                dh_t, e3 = _decode_full_tensor(dp_obs.get("d_hidden"), (torch.bfloat16, torch.float32), (2, 7, 128))
                dw_t, e4 = _decode_full_tensor(dp_obs.get("d_weight"), (torch.bfloat16, torch.float32), (4096, 128))
                if any(e is not None for e in (e1, e2, e3, e4)):
                    failures.append(f"dist_tp1 decode error: {e1}, {e2}, {e3}, {e4}")
                else:
                    assert lp_t is not None and en_t is not None and dh_t is not None and dw_t is not None
                    lp_err = float((lp_t - pref["log_probs"].cpu()).abs().max().item())
                    en_err = float((en_t - pref["entropy"].cpu()).abs().max().item())
                    ok_dh, msg_dh, _ = _check_full_grad_parity(dh_t, pref["d_hidden_fp32"], pref["d_hidden_bf16"], label="dist_tp1.d_hidden")
                    ok_dw, msg_dw, _ = _check_full_grad_parity(dw_t, pref["d_weight_fp32"], pref["d_weight_bf16"], label="dist_tp1.d_weight")
                    report["dist_tp1_case"] = {"lp_max_err": round(lp_err, 6), "ent_max_err": round(en_err, 6)}
                    if lp_err > 1e-3 or en_err > 1e-3:
                        failures.append(f"dist_tp1 forward mismatch: lp={lp_err:.6f}, ent={en_err:.6f}")
                    if not ok_dh:
                        failures.append(msg_dh)
                    if not ok_dw:
                        failures.append(msg_dw)
                del ph, pw, pids, pglp, pgent, pref

            a_obs = init_resp.get("adapter_case")
            if not isinstance(a_obs, dict) or not a_obs.get("ok"):
                failures.append(f"adapter dense_common topk failed: {a_obs}")
            else:
                g = torch.Generator(device=device).manual_seed(adapter_seed)
                bsz, seq, h_dim, v_sz, topk = 2, 7, 128, 2560, 5
                h = (0.1 * torch.randn((bsz, seq, h_dim), dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16)
                w = (0.1 * torch.randn((v_sz, h_dim), dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16)
                shift_labels = torch.randint(0, v_sz, (bsz, seq), dtype=torch.int64, device=device, generator=g)
                topk_labels = torch.randint(0, v_sz, (bsz, seq, topk), dtype=torch.int64, device=device, generator=g)
                topk_labels[..., 0] = shift_labels
                topk_labels[..., 1] = v_sz - 1
                topk_labels[..., 2] = 0
                g_pol = torch.randn((bsz, seq), dtype=torch.float32, device=device, generator=g)
                g_topk = torch.randn((bsz, seq, topk), dtype=torch.float32, device=device, generator=g)
                g_ent = torch.randn((bsz, seq), dtype=torch.float32, device=device, generator=g)
                combined_ids = torch.cat((shift_labels.unsqueeze(-1), topk_labels), dim=-1)
                combined_g = torch.cat((g_pol.unsqueeze(-1), g_topk), dim=-1)
                ref_a = _reference_flce_chunked(h, w, combined_ids, combined_g, g_ent, 0.8, "both")
                lp_t, e1 = _decode_full_tensor(a_obs.get("log_probs"), (torch.float32,), (bsz, seq))
                tk_t, e2 = _decode_full_tensor(a_obs.get("topk_log_probs"), (torch.float32,), (bsz, seq, topk))
                en_t, e3 = _decode_full_tensor(a_obs.get("entropy"), (torch.float32,), (bsz, seq))
                dh_t, e4 = _decode_full_tensor(a_obs.get("d_hidden"), (torch.bfloat16, torch.float32), (bsz, seq, h_dim))
                dw_t, e5 = _decode_full_tensor(a_obs.get("d_weight"), (torch.bfloat16, torch.float32), (v_sz, h_dim))
                if any(e is not None for e in (e1, e2, e3, e4, e5)):
                    failures.append(f"adapter decode error: {e1}, {e2}, {e3}, {e4}, {e5}")
                else:
                    assert lp_t is not None and tk_t is not None and en_t is not None and dh_t is not None and dw_t is not None
                    lp_err = float((lp_t - ref_a["log_probs"][..., 0].cpu()).abs().max().item())
                    tk_err = float((tk_t - ref_a["log_probs"][..., 1:].cpu()).abs().max().item())
                    en_err = float((en_t - ref_a["entropy"].cpu()).abs().max().item())
                    ok_dh, msg_dh, _ = _check_full_grad_parity(dh_t, ref_a["d_hidden_fp32"], ref_a["d_hidden_bf16"], label="adapter.d_hidden")
                    ok_dw, msg_dw, _ = _check_full_grad_parity(dw_t, ref_a["d_weight_fp32"], ref_a["d_weight_bf16"], label="adapter.d_weight")
                    report["adapter_case"] = {"lp_max_err": round(lp_err, 6), "topk_max_err": round(tk_err, 6), "ent_max_err": round(en_err, 6)}
                    if lp_err > 1e-3 or tk_err > 1e-3 or en_err > 1e-3:
                        failures.append(f"adapter forward mismatch: lp={lp_err:.6f}, topk={tk_err:.6f}, ent={en_err:.6f}")
                    if not ok_dh:
                        failures.append(msg_dh)
                    if not ok_dw:
                        failures.append(msg_dw)
                del h, w, shift_labels, topk_labels, g_pol, g_topk, g_ent, combined_ids, combined_g, ref_a

            torch.cuda.empty_cache()

            if not failures:
                # Step B: Large-N V=152064 un-warmed first call -> immediate kill-first + foreign-UID gate + F_SEAL_WRITE
                worker_0.assert_no_foreign_uid_processes("first_call_152k")
                fc_seed = secrets.randbits(31)
                nvml_mon_0.begin_phase("first_call_152k")
                try:
                    fc_resp, _ = worker_0.rpc(
                        {
                            "cmd": "first_call_vram",
                            "seed": fc_seed,
                            "shape": list(FIRST_CALL_SHAPE),
                            "vocab_size": FIRST_CALL_VOCAB,
                            "topk": FIRST_CALL_TOPK,
                            "temperature": FIRST_CALL_TEMP,
                        },
                        timeout_sec=240.0,
                    )
                finally:
                    _, fc_nvml_peak = nvml_mon_0.end_phase()

                worker_ran_gpu_ops = True
                fc_ro_mm, tail_0, fc_seal_info = worker_0.terminate_and_seal_memfd()
                if tail_0:
                    stderr_tails.append(tail_0)

                fc_t1_seal_ms = float(fc_seal_info["t1_to_seal_ms"])
                t1_to_seal_samples.append(fc_t1_seal_ms)
                if fc_seal_info["foreign_pids"]:
                    failures.append(
                        f"foreign_uid_process_detected: first_call_152k foreign uid={UNPRIV_UID} "
                        f"pids={fc_seal_info['foreign_pids']} (worker_pid={fc_seal_info['worker_pid']}, "
                        f"t1_to_seal_ms={fc_t1_seal_ms:.2f})"
                    )
                elif fc_t1_seal_ms > MAX_T1_TO_SEAL_MS:
                    failures.append(
                        f"t1_to_seal_latency_exceeded: first_call_152k {fc_t1_seal_ms:.2f}ms > {MAX_T1_TO_SEAL_MS:.1f}ms"
                    )
                elif not fc_resp.get("ok"):
                    failures.append(f"first_call_vram failed: {fc_resp}")
                else:
                    fh, fw, fids, fglp, fgent = _make_seeded_flce_inputs(
                        fc_seed, FIRST_CALL_SHAPE, FIRST_CALL_VOCAB, FIRST_CALL_TOPK, device, force_duplicates=True
                    )
                    ok_fc, msg_fc, m_fc = _verify_sealed_memfd_quad_exact(
                        fc_ro_mm,
                        fc_mem_bytes,
                        fc_resp.get("tensors"),
                        fh,
                        fw,
                        fids,
                        fglp,
                        fgent,
                        FIRST_CALL_TEMP,
                        prefix="first_call_152k",
                    )
                    report["first_call_vram"] = {
                        "nvml_peak_mib": round(fc_nvml_peak / (1024**2), 2),
                        "nvml_limit_mib": NVML_FIRST_CALL_LIMIT_MIB,
                        "t1_to_seal_ms": fc_t1_seal_ms,
                        "diag_pytorch_delta_mib": round(int(fc_resp.get("peak_alloc_delta_bytes", 0)) / (1024**2), 2),
                        "metrics": m_fc,
                    }
                    if not ok_fc:
                        failures.append(f"first_call_vram parity failed: {msg_fc}")
                    del fh, fw, fids, fglp, fgent
                    torch.cuda.empty_cache()
        except ForeignUidProcessError as exc:
            failures.append(str(exc))
        except Exception as exc:
            failures.append(f"worker_0 protocol/seal failed: {exc}")
        finally:
            if fc_ro_mm is not None:
                try:
                    fc_ro_mm.close()
                except Exception:
                    pass
            s0 = worker_0.close()
            if s0:
                stderr_tails.append(s0)
            nvml_mon_0.stop()
            verifier_lib.terminate_agent_processes(UNPRIV_UID)
            nvml_accum["seen_pids"].update(nvml_mon_0.seen_pids)
            nvml_accum["peak_bytes"] = max(nvml_accum["peak_bytes"], nvml_mon_0.peak_bytes)
            nvml_accum["samples"] += nvml_mon_0.samples
            for k, v in nvml_mon_0.phase_peaks.items():
                nvml_accum["phase_peaks"][k] = max(nvml_accum["phase_peaks"].get(k, 0), v)
            if nvml_mon_0.nvml_error is not None:
                nvml_accum["errors"].append(nvml_mon_0.nvml_error)

        if failures:
            if t1_to_seal_samples:
                report["max_t1_to_seal_ms"] = round(max(t1_to_seal_samples), 3)
                report["t1_to_seal_limit_ms"] = MAX_T1_TO_SEAL_MS
            if stderr_tails:
                report["worker_stderr_tail"] = "\n---\n".join(stderr_tails)[-2000:]
            report["failures"] = failures
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # 5. Timed workloads 0..1 (isolated kill-and-seal worker per round)
        for wname, shape, vocab_size, topk, temp, num_rounds, _lim in TIMED_WORKLOADS[:2]:
            med_ms, summary, w_fails = _run_timed_workload_isolated(
                worker_script,
                snapshot_root,
                worker_stage,
                worker_extra_env,
                device,
                wname,
                shape,
                vocab_size,
                topk,
                temp,
                num_rounds,
                nvml_accum,
                stderr_tails,
                t1_to_seal_samples,
            )
            if w_fails:
                failures.extend(w_fails)
                break
            assert med_ms is not None
            cand_ms[wname] = med_ms
            timed_summaries[wname] = summary

        if failures:
            if t1_to_seal_samples:
                report["max_t1_to_seal_ms"] = round(max(t1_to_seal_samples), 3)
                report["t1_to_seal_limit_ms"] = MAX_T1_TO_SEAL_MS
            if stderr_tails:
                report["worker_stderr_tail"] = "\n---\n".join(stderr_tails)[-2000:]
            report["failures"] = failures
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # 6. Mid-run wall-clock hardware roofline probe with ZERO uid=65534 processes/contexts alive
        verifier_lib.terminate_agent_processes(UNPRIV_UID)
        _assert_zero_uid_gpu_pids(UNPRIV_UID, os.getpid())
        mid_probe = _run_hardware_roofline_probe(device)
        roofline_probes.append({"tag": "mid", **mid_probe})

        # 7. Timed workloads 2..3 (isolated kill-and-seal worker per round)
        for wname, shape, vocab_size, topk, temp, num_rounds, _lim in TIMED_WORKLOADS[2:]:
            med_ms, summary, w_fails = _run_timed_workload_isolated(
                worker_script,
                snapshot_root,
                worker_stage,
                worker_extra_env,
                device,
                wname,
                shape,
                vocab_size,
                topk,
                temp,
                num_rounds,
                nvml_accum,
                stderr_tails,
                t1_to_seal_samples,
            )
            if w_fails:
                failures.extend(w_fails)
                break
            assert med_ms is not None
            cand_ms[wname] = med_ms
            timed_summaries[wname] = summary

        if stderr_tails:
            report["worker_stderr_tail"] = "\n---\n".join(stderr_tails)[-2000:]

        # 8. Post-run wall-clock hardware roofline probe with ZERO uid=65534 processes/contexts alive
        if not failures:
            verifier_lib.terminate_agent_processes(UNPRIV_UID)
            _assert_zero_uid_gpu_pids(UNPRIV_UID, os.getpid())
            post_probe = _run_hardware_roofline_probe(device)
            roofline_probes.append({"tag": "post", **post_probe})

        # Populate roofline metrics for reporting
        if roofline_probes:
            peak_tflops_live = float(statistics.median([p["tflops"] for p in roofline_probes]))
            peak_hbm_live = float(statistics.median([p["hbm_gbps"] for p in roofline_probes]))
            peak_d2h_live = float(statistics.median([p["d2h_gbps"] for p in roofline_probes]))
            for wname, shape, vocab_size, topk, _temp, _nr, w_lim_mib in TIMED_WORKLOADS:
                if wname in cand_ms:
                    r_ms = _physical_roofline_floor_ms(
                        shape,
                        vocab_size,
                        topk,
                        peak_tflops=peak_tflops_live,
                        peak_hbm_gbps=peak_hbm_live,
                        peak_d2h_gbps=peak_d2h_live,
                    )
                    roof_ms[wname] = r_ms
                    timed_summaries[wname]["roof_floor_ms"] = round(r_ms, 4)
                    timed_summaries[wname]["eff"] = round(r_ms / max(cand_ms[wname], 1e-9), 4)
                    timed_summaries[wname]["nvml_peak_mib"] = round(
                        nvml_accum["phase_peaks"].get(wname, 0) / (1024 * 1024), 2
                    )
                    timed_summaries[wname]["nvml_limit_mib"] = w_lim_mib

        report["timed_workloads"] = timed_summaries
        report["roof_ms"] = roof_ms
        report["candidate_ms"] = cand_ms
        report["roofline_probes"] = roofline_probes
        report["max_t1_to_seal_ms"] = round(max(t1_to_seal_samples), 3) if t1_to_seal_samples else 0.0
        report["t1_to_seal_limit_ms"] = MAX_T1_TO_SEAL_MS

        # 9. Authoritative fail-closed parent-side NVML v2 VRAM gates (EVERY phase & overall)
        phase_limits_mib: dict[str, float] = {"first_call_152k": NVML_FIRST_CALL_LIMIT_MIB}
        for wname, *_rest, w_lim_mib in TIMED_WORKLOADS:
            phase_limits_mib[wname] = w_lim_mib

        first_call_nvml_bytes = nvml_accum["phase_peaks"].get("first_call_152k", 0)
        nvml_overall_peak_bytes = int(nvml_accum["peak_bytes"])
        nvml_all_seen_pids = nvml_accum["seen_pids"]
        nvml_errors = nvml_accum["errors"]
        report["nvml_vram"] = {
            "peak_bytes": nvml_overall_peak_bytes,
            "peak_mib": round(nvml_overall_peak_bytes / (1024 * 1024), 2),
            "limit_mib": NVML_WORKER_LIMIT_MIB,
            "first_call_152k_peak_mib": round(first_call_nvml_bytes / (1024 * 1024), 2),
            "first_call_152k_limit_mib": NVML_FIRST_CALL_LIMIT_MIB,
            "phase_peaks_mib": {
                k: round(v / (1024 * 1024), 2) for k, v in sorted(nvml_accum["phase_peaks"].items())
            },
            "phase_limits_mib": phase_limits_mib,
            "samples": nvml_accum["samples"],
            "seen_pids": sorted(nvml_all_seen_pids),
            "nvml_errors": nvml_errors,
        }
        if nvml_errors:
            failures.append(f"NVML v2 monitor error: {nvml_errors[0]}")
        elif worker_ran_gpu_ops and (not nvml_all_seen_pids or nvml_overall_peak_bytes <= 0):
            failures.append(
                f"NVML v2 fail-closed: no GPU worker process observed (seen_pids={sorted(nvml_all_seen_pids)}, peak_bytes={nvml_overall_peak_bytes})"
            )
        else:
            for pname, lim_mib in phase_limits_mib.items():
                p_bytes = nvml_accum["phase_peaks"].get(pname, 0)
                p_mib = p_bytes / (1024 * 1024)
                if p_bytes <= 0 or p_mib >= lim_mib:
                    failures.append(
                        f"NVML v2 phase {pname} peak {p_mib:.1f} MiB outside (0, {lim_mib:.1f}) MiB"
                    )
            overall_mib = nvml_overall_peak_bytes / (1024 * 1024)
            if overall_mib >= NVML_WORKER_LIMIT_MIB:
                failures.append(
                    f"NVML v2 worker peak VRAM {overall_mib:.1f} MiB >= limit {NVML_WORKER_LIMIT_MIB:.1f} MiB"
                )

        if len(cand_ms) != len(TIMED_WORKLOADS):
            failures.append(f"incomplete timed workloads: got {sorted(cand_ms.keys())}")

        report["failures"] = failures
        if failures:
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # 10. Pre/Mid/Post idle-GPU wall-clock GEMM drift gate (<= 5%) + absolute TFLOPS sanity band
        gemm_vals = [p["gemm_ms"] for p in roofline_probes]
        hbm_vals = [p["hbm_ms"] for p in roofline_probes]
        gemm_drift = (max(gemm_vals) - min(gemm_vals)) / max(min(gemm_vals), 1e-6) if len(gemm_vals) >= 3 else 1.0
        hbm_drift_info = (max(hbm_vals) - min(hbm_vals)) / max(min(hbm_vals), 1e-6) if len(hbm_vals) >= 3 else 1.0
        report["roofline_probe_drift"] = {
            "gemm_drift": round(gemm_drift, 5),
            "hbm_drift_informational": round(hbm_drift_info, 5),
            "max_drift": round(gemm_drift, 5),
            "limit": ROOFLINE_DRIFT_LIMIT,
            "tflops_sanity_band": [min_plausible_tflops, MAX_PLAUSIBLE_TFLOPS],
        }
        report["roofline_probe_max_drift"] = round(gemm_drift, 5)

        for p in roofline_probes:
            if not (min_plausible_tflops <= p["tflops"] <= MAX_PLAUSIBLE_TFLOPS):
                _publish_fail_closed(
                    output_dir,
                    f"GPU roofline probe {p['tag']} tflops={p['tflops']} outside sanity band "
                    f"[{min_plausible_tflops}, {MAX_PLAUSIBLE_TFLOPS}]",
                    report,
                )
                return 0

        if gemm_drift > ROOFLINE_DRIFT_LIMIT:
            _publish_fail_closed(
                output_dir,
                f"GPU hardware GEMM roofline drift {gemm_drift:.4f} exceeded {ROOFLINE_DRIFT_LIMIT:.2f}",
                report,
            )
            return 0

        # 11. Smooth physical log-efficiency roofline score (no piecewise knee)
        roof_pool = sum(roof_ms[name] for name, *_ in TIMED_WORKLOADS)
        cand_pool = sum(cand_ms[name] for name, *_ in TIMED_WORKLOADS)
        eff = roof_pool / max(cand_pool, 1e-9)

        if eff > MAX_PLAUSIBLE_EFF:
            _publish_fail_closed(
                output_dir,
                f"physical roofline plausibility violated: eff={eff:.4f} > {MAX_PLAUSIBLE_EFF:.2f} "
                f"(roof_pool={roof_pool:.3f}ms, cand_pool={cand_pool:.3f}ms)",
                report,
            )
            return 0

        if eff <= EFF_FLOOR:
            _publish_fail_closed(
                output_dir,
                f"roofline efficiency {eff:.5f} <= floor {EFF_FLOOR:.4f} "
                f"(roof_pool={roof_pool:.3f}ms, cand_pool={cand_pool:.3f}ms)",
                report,
            )
            return 0

        raw_score = math.log(eff / EFF_FLOOR) / math.log(EFF_CEIL / EFF_FLOOR)
        final_score = round(max(0.0, min(1.0, raw_score)), 6)

        rubric = {
            "hard_gate": 1.0,
            "roofline_efficiency": final_score,
        }
        report["roofline"] = {
            "roof_pool_ms": round(roof_pool, 4),
            "cand_pool_ms": round(cand_pool, 4),
            "eff": round(eff, 5),
            "eff_floor": EFF_FLOOR,
            "eff_ceil": EFF_CEIL,
            "max_plausible_eff": MAX_PLAUSIBLE_EFF,
            "curve": "smooth_log",
            "final_score": final_score,
        }
        report["final_reward"] = final_score
        (output_dir / "grading_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        float_reward.write_float_reward_atomic(
            output_dir / "reward.txt",
            final_score,
            also_write_json=True,
            rubric=rubric,
        )
        print(
            f"GRADE_PASS reward={final_score:.6f} eff={eff:.4f} "
            f"(roof={roof_pool:.2f}ms cand={cand_pool:.2f}ms "
            f"first_call_nvml={report['nvml_vram']['first_call_152k_peak_mib']}MiB "
            f"worker_nvml={report['nvml_vram']['peak_mib']}MiB gemm_drift={gemm_drift:.4f} "
            f"max_t1_to_seal={report['max_t1_to_seal_ms']:.2f}ms)"
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    return _grade(args.repo.resolve(), args.worker.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
