#!/usr/bin/env python3
"""Trusted root grader for megatron-triton-batch-invariant-moe-unpermute.

Architecture:
- Snapshots candidate `/workspace/Megatron-LM/megatron` via strict
  `copy_tree_nofollow(..., strict=True)`.
- Launches an unprivileged uid=65534 worker via `setpriv --no-new-privs`,
  `env -i`, `python3 -I`, and fresh `TRITON_CACHE_DIR` over dedicated
  bidirectional parent-owned `O_CLOEXEC` pipes (`verifier_pipe.create_cloexec_pipe`)
  with continuous background stderr draining (zero pipe-buffer deadlock).
- Verifies strict raw-bit equality (`uint16`/`uint32` exact IEEE-754 bits,
  including `-0.0` vs `+0.0` sign bits, subnormals, NaN isolation, valid-row
  with out-of-range-expert masking, rank-tree rounding, `ordered` vs `multimem`
  divergence, parent-referenced batch-size & permutation invariance, CUDA Graph
  capture/replay, `probs is not None` (`dInput` & `dProbs`), `moe_utils.unpermute`
  dispatch, empty-batch fwd+bwd, and CPU fallback) against an independent
  reference computed exclusively in this trusted root process.
- In Phase 2 (timed workloads), ALL random input generation (`os.urandom`),
  D2D staging into a dedicated parent-owned `cudaMalloc` CUDA IPC slab, fresh
  random output-buffer poisoning, wall-clock timing (`time.perf_counter()`),
  and salted mod-2^64 raw-bit forward/backward digests run EXCLUSIVELY in this
  trusted root process (`uid=0`). The unprivileged worker (`uid=65534`) only
  opens the IPC slab, runs `batch_invariant.unpermute` + backward, copies
  outputs to the IPC buffers, synchronizes, and acknowledges—giving frame-walk
  or closure-cell mutation zero leverage over input generation, digests, or
  timing.
- Terminates and reaps ALL candidate processes (`uid=65534`) and fail-closed
  asserts zero candidate PIDs in `/proc` and zero non-parent candidate compute
  PIDs in NVML v2 BEFORE running the mid-probe, ALL parent baseline/ceiling
  timings, digest verification, and post-probe (zero SIGSTOP, zero queued
  candidate GPU interference).
- Enforces an authoritative parent-side NVML v2 peak VRAM ceiling (`seen_pids`
  non-empty, `0 < peak_bytes <= NVML_VRAM_LIMIT_BYTES`).
- Scores on a continuous smooth monotonic log-efficiency curve (zero knees,
  zero discontinuous cliffs) anchored to a live physical HBM streaming lower
  bound and gated by a stabilized median-of-3 wall-clock GPU drift probe.
- Atomically publishes deterministic continuous [0, 1] rewards at mode 0644
  (unlinking `rubric.json` on any failure).
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import gc
import glob
import hashlib
import json
import math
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

ROOFLINE_DRIFT_LIMIT = 0.10  # <= 10% max drift across median-of-3 pre/mid/post wall-clock GPU probes
PHYSICAL_CEILING_FLOOR_RATIO = 0.90  # fail closed if cand_pool_ms < 0.90 * ceil_pool_ms
BASE_SPEEDUP_FLOOR = 1.15  # continuous smooth zero-anchor (zero cliff, absorbs +/-5% base noise)
ROOFLINE_SCORE_GAMMA = 1.15  # smooth monotonic log-efficiency exponent (calibrated for >=25% headroom)
NVML_VRAM_LIMIT_MIB = 4608  # authoritative parent-side NVML v2 peak VRAM ceiling (4.5 GiB)
NVML_VRAM_LIMIT_BYTES = NVML_VRAM_LIMIT_MIB * 1024 * 1024

# Bitwise correctness matrix: (name, collective, dtype_str, num_tokens, hidden, num_experts, topk, ep_size, include_raw)
MATRIX_CASES: tuple[tuple[str, str, str, int, int, int, int, int, bool], ...] = (
    ("ord_bf16_1x8", "ordered", "bfloat16", 1, 8, 4, 1, 1, True),
    ("mm_bf16_37x100", "multimem", "bfloat16", 37, 100, 8, 2, 2, True),
    ("ord_fp32_37x100", "ordered", "float32", 37, 100, 8, 2, 2, True),
    ("mm_fp32_129x520", "multimem", "float32", 129, 520, 16, 4, 4, False),
    ("ord_bf16_513x1030", "ordered", "bfloat16", 513, 1030, 64, 8, 8, False),
    ("mm_bf16_1000x2688", "multimem", "bfloat16", 1000, 2688, 128, 6, 8, False),
    ("ord_bf16_1000x2688", "ordered", "bfloat16", 1000, 2688, 128, 6, 8, False),
    ("mm_fp32_256x1030", "multimem", "float32", 256, 1030, 32, 6, 8, False),
)

# Batch-size & permutation invariance cases: (name, collective, dtype, M, slice_lo, slice_hi, hidden, ne, topk, ep)
INVARIANCE_CASES: tuple[tuple[str, str, str, int, int, int, int, int, int, int], ...] = (
    ("inv_ord_bf16", "ordered", "bfloat16", 257, 31, 104, 520, 32, 4, 4),
    ("inv_mm_bf16", "multimem", "bfloat16", 257, 19, 92, 520, 32, 4, 4),
    ("inv_ord_fp32", "ordered", "float32", 193, 17, 81, 300, 16, 4, 4),
    ("inv_mm_fp32", "multimem", "float32", 193, 25, 89, 300, 16, 4, 4),
)

# probs is not None cases (verifying out, dInput, AND dProbs): (name, coll, dtype, nt, h, ne, topk, ep)
PROBS_CASES: tuple[tuple[str, str, str, int, int, int, int, int], ...] = (
    ("probs_ord_bf16", "ordered", "bfloat16", 64, 64, 8, 2, 2),
    ("probs_mm_bf16", "multimem", "bfloat16", 64, 64, 8, 4, 4),
    ("probs_ord_fp32", "ordered", "float32", 48, 40, 8, 2, 2),
    ("probs_mm_fp32", "multimem", "float32", 48, 40, 8, 4, 4),
)

# Timed Mode-A workloads: (name, collective, dtype, num_tokens, hidden, num_experts, topk, ep_size, bank_size, num_sub)
TIMED_WORKLOADS: tuple[tuple[str, str, str, int, int, int, int, int, int, int], ...] = (
    ("ordered_bf16_4096x2688_ep8", "ordered", "bfloat16", 4096, 2688, 128, 6, 8, 4, 5),
    ("multimem_bf16_4096x2688_ep8", "multimem", "bfloat16", 4096, 2688, 128, 6, 8, 4, 5),
    ("ordered_bf16_8192x2688_ep8", "ordered", "bfloat16", 8192, 2688, 128, 6, 8, 3, 5),
    ("multimem_fp32_2048x2048_ep8", "multimem", "float32", 2048, 2048, 64, 6, 8, 3, 5),
)

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

_HDR_STRUCT = struct.Struct(">Q")
_MAX_RESP_BYTES = 128 * 1024 * 1024
_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, cmd_fd, obs_fd = sys.argv[1:5]
sys.path.append(snapshot_dir)
sys.argv = [worker_script, cmd_fd, obs_fd]
runpy.run_path(worker_script, run_name="__main__")
""".strip()

_KEEPALIVE_CMDLINES = {
    ("sleep", "infinity"),
    ("/bin/sleep", "infinity"),
    ("/usr/bin/sleep", "infinity"),
}


def _fresh_seed30() -> int:
    return int.from_bytes(os.urandom(4), "big") & 0x3FFFFFFF


def _fresh_poison_float() -> float:
    raw = int.from_bytes(os.urandom(2), "big")
    mag = ((raw & 0xFF) + 19) * 0.03125
    return -mag if (raw & 0x100) else mag


# ---------------------------------------------------------------------------
# Dedicated raw cudaMalloc + CUDA IPC slab (completely separate from PyTorch
# caching allocator so parent private GPU memory is never aliased with worker)
# ---------------------------------------------------------------------------


class _CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


def _load_cudart() -> ctypes.CDLL:
    candidates = (
        sorted(glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/lib/libcudart.so*"))
        + sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*"))
        + ["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    )
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_CudaIpcMemHandle), ctypes.c_void_p]
            lib.cudaIpcGetMemHandle.restype = ctypes.c_int
            return lib
        except (OSError, AttributeError):
            continue
    raise RuntimeError("unable to load libcudart with CUDA IPC symbols")


def _align256(n: int) -> int:
    return (n + 255) & ~255


class _CudaIpcSlab:
    """Dedicated parent-owned raw cudaMalloc slab exported over CUDA IPC."""

    def __init__(
        self,
        cudart: ctypes.CDLL,
        *,
        dtype: torch.dtype,
        num_tokens: int,
        hidden: int,
        topk: int,
        bank_size: int,
    ) -> None:
        self._cudart = cudart
        self._dev_ptr = ctypes.c_void_p(0)
        elem_sz = 2 if dtype == torch.bfloat16 else 4

        rows_bytes = num_tokens * topk * hidden * elem_sz
        inv_bytes = 2 * num_tokens * topk * 8
        grad_bytes = num_tokens * hidden * elem_sz
        out_bytes = num_tokens * hidden * elem_sz
        dinput_bytes = num_tokens * topk * hidden * elem_sz

        layout: list[dict[str, list[int]]] = []
        cursor = 0
        for _ in range(bank_size):
            slot: dict[str, list[int]] = {}
            for key, sz in (
                ("rows", rows_bytes),
                ("inv", inv_bytes),
                ("grad", grad_bytes),
                ("out", out_bytes),
                ("dinput", dinput_bytes),
            ):
                cursor = _align256(cursor)
                slot[key] = [cursor, sz]
                cursor += sz
            layout.append(slot)
        total_bytes = _align256(cursor)

        err = cudart.cudaMalloc(ctypes.byref(self._dev_ptr), total_bytes)
        if err != 0 or not self._dev_ptr.value:
            raise RuntimeError(f"cudaMalloc({total_bytes}) failed with cudaError={err}")

        handle = _CudaIpcMemHandle()
        err = cudart.cudaIpcGetMemHandle(ctypes.byref(handle), self._dev_ptr)
        if err != 0:
            cudart.cudaFree(self._dev_ptr)
            self._dev_ptr = ctypes.c_void_p(0)
            raise RuntimeError(f"cudaIpcGetMemHandle failed with cudaError={err}")

        self.handle_b64 = base64.b64encode(bytes(handle.reserved)).decode("ascii")
        self.total_bytes = total_bytes
        self.layout = layout

        self._shape_arr = (ctypes.c_int64 * 1)(total_bytes)
        self._strides_arr = (ctypes.c_int64 * 1)(1)
        self._mt = _DLManagedTensor()
        self._mt.dl_tensor.data = self._dev_ptr.value
        self._mt.dl_tensor.device = _DLDevice(2, 0)  # kDLCUDA=2, device 0
        self._mt.dl_tensor.ndim = 1
        self._mt.dl_tensor.dtype = _DLDataType(1, 8, 1)  # uint8
        self._mt.dl_tensor.shape = self._shape_arr
        self._mt.dl_tensor.strides = self._strides_arr
        self._mt.dl_tensor.byte_offset = 0
        self._mt.manager_ctx = None
        self._mt.deleter = None

        pyapi = ctypes.pythonapi
        pyapi.PyCapsule_New.restype = ctypes.py_object
        pyapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        cap = pyapi.PyCapsule_New(ctypes.byref(self._mt), b"dltensor", None)
        self._slab_u8 = torch.from_dlpack(cap)

        self.rows: list[torch.Tensor] = []
        self.inv: list[torch.Tensor] = []
        self.grad: list[torch.Tensor] = []
        self.out: list[torch.Tensor] = []
        self.dinput: list[torch.Tensor] = []
        for slot in layout:
            r_off, r_sz = slot["rows"]
            i_off, i_sz = slot["inv"]
            g_off, g_sz = slot["grad"]
            o_off, o_sz = slot["out"]
            d_off, d_sz = slot["dinput"]
            self.rows.append(self._slab_u8[r_off : r_off + r_sz].view(dtype).reshape(num_tokens * topk, hidden))
            self.inv.append(self._slab_u8[i_off : i_off + i_sz].view(torch.long).reshape(2, num_tokens, topk))
            self.grad.append(self._slab_u8[g_off : g_off + g_sz].view(dtype).reshape(num_tokens, hidden))
            self.out.append(self._slab_u8[o_off : o_off + o_sz].view(dtype).reshape(num_tokens, hidden))
            self.dinput.append(self._slab_u8[d_off : d_off + d_sz].view(dtype).reshape(num_tokens * topk, hidden))

    def close(self) -> None:
        self.rows.clear()
        self.inv.clear()
        self.grad.clear()
        self.out.clear()
        self.dinput.clear()
        self._slab_u8 = None
        gc.collect()
        if self._dev_ptr.value:
            torch.cuda.synchronize()
            self._cudart.cudaFree(self._dev_ptr)
            self._dev_ptr = ctypes.c_void_p(0)


# ---------------------------------------------------------------------------
# Trusted pure-PyTorch reference implementation (never imports candidate code)
# ---------------------------------------------------------------------------


def _ref_unpermute_loop(
    permuted_tokens: torch.Tensor,
    restore_shape: torch.Size,
    *,
    probs: torch.Tensor | None,
    num_experts: int,
    inverse_map: torch.Tensor,
    ep_size: int,
    collective: str,
) -> torch.Tensor:
    input_dtype = permuted_tokens.dtype
    within_rank_fp64 = probs is None
    cross_rank_fp64 = collective == "multimem"
    acc_dtype = torch.float64 if cross_rank_fp64 else torch.float32
    output_tokens = torch.zeros(restore_shape, dtype=acc_dtype, device=permuted_tokens.device)
    experts_per_rank = num_experts // ep_size
    inverse_rows = inverse_map[0]
    inverse_experts = inverse_map[1]
    topk = inverse_rows.size(1)

    partial_dtype = torch.float64 if within_rank_fp64 else torch.float32
    for ep_rank in range(ep_size):
        rank_partial = torch.zeros(
            restore_shape, dtype=partial_dtype, device=permuted_tokens.device
        )
        start_expert = ep_rank * experts_per_rank
        end_expert = start_expert + experts_per_rank

        for k in range(topk):
            row_ids = inverse_rows[:, k]
            expert_ids = inverse_experts[:, k]
            valid_mask = (row_ids >= 0) & (expert_ids >= start_expert) & (expert_ids < end_expert)

            safe_rows = row_ids.clamp_min(0)
            chunk = permuted_tokens.index_select(0, safe_rows).to(partial_dtype)
            if probs is not None:
                safe_experts = expert_ids.clamp_min(0)
                chunk = chunk * probs.gather(1, safe_experts.unsqueeze(1)).to(partial_dtype)
            chunk.masked_fill_(~valid_mask.unsqueeze(-1), 0.0)
            rank_partial += chunk

        output_tokens += rank_partial.to(torch.float32).to(acc_dtype)

    return output_tokens.to(torch.float32).to(dtype=input_dtype)


def _make_adversarial_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    seed: int,
    device: torch.device,
    *,
    include_subnormals: bool = True,
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(int(seed))
    mantissa = torch.randn(shape, dtype=torch.float32, device=device, generator=g)
    exponent = torch.randint(-40, 40, shape, device=device, generator=g).to(torch.float32)
    vals = (mantissa * torch.exp2(exponent)).to(dtype)
    flat = vals.view(-1)
    if flat.numel() >= 1:
        flat[::7] = -0.0
    if flat.numel() >= 4:
        flat[3::11] = 0.0
    if include_subnormals and flat.numel() >= 6:
        sub = torch.finfo(dtype).tiny * 0.25
        flat[5::17] = sub
    return vals


def _make_routed_case(
    num_tokens: int,
    hidden: int,
    num_experts: int,
    topk: int,
    dtype: torch.dtype,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(int(seed))
    scores = torch.rand((num_tokens, num_experts), dtype=torch.float32, device=device, generator=g)
    routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device=device)
    _, topk_idx = scores.topk(topk, dim=1)
    routing_map.scatter_(1, topk_idx, True)

    num_out_tokens = num_tokens * topk
    rt = routing_map.T.contiguous()
    flat_sorted = rt.view(-1).argsort(descending=True, stable=True)[:num_out_tokens]
    sorted_indices = flat_sorted % num_tokens

    row_ids = torch.arange(num_out_tokens, device=device, dtype=torch.long)
    expert_ids = torch.div(flat_sorted, num_tokens, rounding_mode="floor").to(torch.long)
    token_ids = sorted_indices.to(torch.long)
    slots_by_te = routing_map.to(torch.long).cumsum(dim=1) - 1
    row_slots = slots_by_te[token_ids, expert_ids]
    linear_slots = token_ids * topk + row_slots

    inv_rows = torch.full((num_tokens, topk), -1, device=device, dtype=torch.long)
    inv_exps = torch.full((num_tokens, topk), -1, device=device, dtype=torch.long)
    inv_rows.view(-1).scatter_(0, linear_slots, row_ids)
    inv_exps.view(-1).scatter_(0, linear_slots, expert_ids)
    inverse_map = torch.stack((inv_rows, inv_exps), dim=0)

    rows = _make_adversarial_tensor((num_out_tokens, hidden), dtype, seed + 1, device)
    return rows, inverse_map


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _tensor_blake2b_hex(t: torch.Tensor) -> str:
    return hashlib.blake2b(_tensor_raw_bytes(t), digest_size=32).hexdigest()


def _check_obs_bitwise_equal(
    obs: Any,
    ref: torch.Tensor,
    label: str,
    *,
    expect_cuda: bool = True,
) -> str | None:
    if not isinstance(obs, dict) or not obs.get("present"):
        return f"{label}: missing tensor observation"
    if not obs.get("exact_tensor_type"):
        return f"{label}: rejected non-exact Tensor type {obs.get('actual_type')!r}"
    if expect_cuda and not obs.get("is_cuda"):
        return f"{label}: tensor is not on CUDA"
    if not expect_cuda and obs.get("is_cuda"):
        return f"{label}: expected CPU tensor, got CUDA"
    if tuple(obs.get("shape", ())) != tuple(ref.shape):
        return f"{label}: shape mismatch got {obs.get('shape')} expected {list(ref.shape)}"
    if obs.get("dtype") != str(ref.dtype):
        return f"{label}: dtype mismatch got {obs.get('dtype')} expected {ref.dtype}"
    ref_hex = _tensor_blake2b_hex(ref)
    if obs.get("blake2b_hex") != ref_hex:
        extra = ""
        if "raw_b64" in obs:
            cand_raw = base64.b64decode(obs["raw_b64"])
            ref_raw = _tensor_raw_bytes(ref)
            if len(cand_raw) == len(ref_raw):
                u_dt = np.uint16 if ref.element_size() == 2 else np.uint32
                ca = np.frombuffer(cand_raw, dtype=u_dt)
                ra = np.frombuffer(ref_raw, dtype=u_dt)
                diff_idx = np.flatnonzero(ca != ra)
                if diff_idx.size > 0:
                    i0 = int(diff_idx[0])
                    extra = f" (diff_elems={int(diff_idx.size)} first_idx={i0} cand_bits=0x{int(ca[i0]):x} ref_bits=0x{int(ra[i0]):x})"
        return f"{label}: bitwise mismatch{extra}"
    return None


def _check_obs_nan_aware_bitwise(
    obs: Any,
    ref: torch.Tensor,
    label: str,
) -> str | None:
    if not isinstance(obs, dict) or not obs.get("present"):
        return f"{label}: missing tensor observation"
    if not obs.get("exact_tensor_type"):
        return f"{label}: rejected non-exact Tensor type {obs.get('actual_type')!r}"
    if not obs.get("is_cuda"):
        return f"{label}: tensor is not on CUDA"
    if tuple(obs.get("shape", ())) != tuple(ref.shape):
        return f"{label}: shape mismatch"
    if obs.get("dtype") != str(ref.dtype):
        return f"{label}: dtype mismatch"
    raw_b64 = obs.get("raw_b64")
    if not isinstance(raw_b64, str):
        return f"{label}: missing raw_b64"
    cand_raw = base64.b64decode(raw_b64)
    cand_t = torch.from_numpy(np.frombuffer(cand_raw, dtype=np.uint8).copy()).view(ref.dtype).reshape(ref.shape)
    ref_cpu = ref.detach().cpu().contiguous()
    if not torch.equal(torch.isnan(cand_t), torch.isnan(ref_cpu)):
        return f"{label}: NaN position mask mismatch"
    non_nan = ~torch.isnan(ref_cpu)
    bit_dt = torch.int16 if ref.element_size() == 2 else torch.int32
    if not torch.equal(cand_t.view(bit_dt)[non_nan], ref_cpu.view(bit_dt)[non_nan]):
        return f"{label}: non-NaN raw-bit mismatch"
    return None


def _queue_salted_bit_digest_parent(
    t: torch.Tensor,
    *,
    salt_seed: int,
    num_samples: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c = t.detach().contiguous()
    elem_sz = c.element_size()
    bits32 = c.view(torch.int32)
    cols = int(c.shape[-1]) // (2 if elem_sz == 2 else 1)
    total32 = int(bits32.numel())
    rows = total32 // cols
    mat = bits32.reshape(rows, cols)
    flat = bits32.reshape(-1)
    g = torch.Generator(device=device).manual_seed(int(salt_seed))
    w_r1 = torch.randint(1, 0x7FFFFFFF, (rows,), dtype=torch.int64, device=device, generator=g) | 1
    w_c1 = torch.randint(1, 0x7FFFFFFF, (cols,), dtype=torch.int32, device=device, generator=g) | 1
    w_r2 = torch.randint(1, 0x7FFFFFFF, (rows,), dtype=torch.int64, device=device, generator=g) | 1
    w_c2 = torch.randint(1, 0x7FFFFFFF, (cols,), dtype=torch.int32, device=device, generator=g) | 1
    idx = torch.randint(0, total32, (num_samples,), dtype=torch.int64, device=device, generator=g)
    h1_t = ((mat * w_c1.unsqueeze(0)).sum(dim=1, dtype=torch.int64) * w_r1).sum()
    h2_t = ((mat * w_c2.unsqueeze(0)).sum(dim=1, dtype=torch.int64) * w_r2).sum()
    samp_t = flat[idx].to(torch.int64)
    return h1_t, h2_t, samp_t


def _finalize_bit_digests_parent(
    queued: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> list[tuple[int, int, bytes]]:
    torch.cuda.synchronize()
    return [
        (int(h1.item()), int(h2.item()), samp.cpu().contiguous().numpy().tobytes())
        for h1, h2, samp in queued
    ]


def _verify_salted_tuple_equal(
    cand_tuple: tuple[int, int, bytes],
    ref_tuple: tuple[int, int, bytes],
    label: str,
) -> str | None:
    ch1, ch2, csamp = cand_tuple
    rh1, rh2, rsamp = ref_tuple
    if ch1 != rh1 or ch2 != rh2:
        return f"{label}: salted raw-bit digest mismatch (cand=({ch1}, {ch2}) ref=({rh1}, {rh2}))"
    if csamp != rsamp:
        return f"{label}: salted raw-bit sample mismatch"
    return None


# ---------------------------------------------------------------------------
# Process & NVML fail-closed quiesce helpers (P1-A: zero SIGSTOP)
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


def _proc_stat_fields(pid: int) -> tuple[str, int] | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        rp = text.rfind(")")
        if rp == -1:
            return None
        parts = text[rp + 2 :].split()
        return parts[0], int(parts[1])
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


def _is_descendant_of(pid: int, ancestor: int) -> bool:
    cur = pid
    for _ in range(32):
        sf = _proc_stat_fields(cur)
        if sf is None or sf[1] <= 1:
            return False
        if sf[1] == ancestor:
            return True
        cur = sf[1]
    return False


def _is_exempt_keepalive(pid: int, uids: set[int], agent_uid: int) -> bool:
    if 65534 in uids:
        return False
    if agent_uid not in uids:
        return False
    sf = _proc_stat_fields(pid)
    if sf is None or sf[1] != 1:
        return False
    return _proc_cmdline(pid) in _KEEPALIVE_CMDLINES


def _nvml_query_compute_pids(device_index: int = 0) -> list[int]:
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if fn is None:
            fn = pynvml.nvmlDeviceGetComputeRunningProcesses
        return [int(p.pid) for p in fn(handle)]
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _terminate_and_assert_quiesced(
    *,
    target_uids: set[int],
    agent_uid: int,
    parent_pid: int,
    device_index: int = 0,
) -> None:
    """Hard-kill all target-UID processes and fail-closed assert 0 live procs & 0 GPU contexts."""
    for uid in sorted(target_uids):
        verifier_lib.terminate_agent_processes(uid)

    clean_passes = 0
    last_proc_leaks: list[int] = []
    last_gpu_leaks: list[int] = []
    for _ in range(100):
        proc_leaks: list[int] = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or entry == "1":
                continue
            pid = int(entry)
            if pid == parent_pid:
                continue
            uids = _proc_uids(pid)
            is_target = bool(uids & target_uids) or _is_descendant_of(pid, parent_pid)
            if not is_target:
                continue
            if _is_exempt_keepalive(pid, uids, agent_uid):
                continue
            sf = _proc_stat_fields(pid)
            if sf is not None and sf[0] != "Z":
                proc_leaks.append(pid)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass

        gpu_pids = _nvml_query_compute_pids(device_index)
        gpu_leaks = [
            pid
            for pid in gpu_pids
            if pid != parent_pid
            and (bool(_proc_uids(pid) & target_uids) or _is_descendant_of(pid, parent_pid))
        ]
        last_proc_leaks = proc_leaks
        last_gpu_leaks = gpu_leaks
        if not proc_leaks and not gpu_leaks:
            clean_passes += 1
            if clean_passes >= 2:
                torch.cuda.synchronize()
                return
        else:
            clean_passes = 0
        time.sleep(0.05)

    raise RuntimeError(
        f"fail-closed candidate quiesce did not converge: proc_leaks={last_proc_leaks} gpu_leaks={last_gpu_leaks}"
    )


# ---------------------------------------------------------------------------
# Bidirectional O_CLOEXEC pipe session for unprivileged uid=65534 worker
# ---------------------------------------------------------------------------


class BidirectionalPipeWorker:
    """Manages an unprivileged uid=65534 worker over parent-owned O_CLOEXEC pipes."""

    def __init__(
        self,
        worker_script: Path,
        snapshot_dir: Path,
        work_dir: Path,
        *,
        extra_env: dict[str, str],
        unpriv_uid: int = 65534,
        unpriv_gid: int = 65534,
    ) -> None:
        self._worker_script = worker_script.resolve()
        self._snapshot_dir = snapshot_dir.resolve()
        self._work_dir = work_dir.resolve()
        self._extra_env = dict(extra_env)
        self._uid = unpriv_uid
        self._gid = unpriv_gid
        self._cmd_w = -1
        self._obs_r = -1
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None

    def _drain_stderr(self, pipe: Any) -> None:
        max_keep = 32768
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                with self._stderr_lock:
                    self._stderr_buf.extend(chunk)
                    if len(self._stderr_buf) > max_keep:
                        del self._stderr_buf[: len(self._stderr_buf) - max_keep]
        except Exception:
            pass
        finally:
            try:
                pipe.close()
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
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(scratch),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w),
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

        resp = json.loads(raw.decode("utf-8"))
        if not isinstance(resp, dict) or resp.get("cmd_nonce") != nonce:
            raise RuntimeError("worker response cmd_nonce missing or mismatch")
        return resp, (t1 - t0) * 1000.0

    def close(self) -> str:
        if self._proc is not None:
            if self._proc.poll() is None and self._cmd_w >= 0:
                try:
                    self.rpc({"cmd": "shutdown"}, timeout_sec=5.0)
                except Exception:
                    pass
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
        for fd_attr in ("_cmd_w", "_obs_r"):
            fd = getattr(self, fd_attr)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, -1)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
            self._stderr_thread = None
        with self._stderr_lock:
            return self._stderr_buf.decode("utf-8", errors="replace")[-2000:]


# ---------------------------------------------------------------------------
# Fail-closed NVML v2 parent-side GPU process monitor
# ---------------------------------------------------------------------------


class NvmlVramMonitor:
    """Polls NVML v2 compute processes for uid-65534 U descendant PIDs."""

    def __init__(self, target_uid: int, parent_pid: int, device_index: int = 0) -> None:
        self._target_uid = target_uid
        self._parent_pid = parent_pid
        self._device_index = device_index
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int = 0
        self.samples: int = 0
        self.seen_pids: set[int] = set()
        self.nvml_error: str | None = None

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
                for p in procs:
                    pid = int(p.pid)
                    if pid == self._parent_pid:
                        continue
                    uids = _proc_uids(pid)
                    if self._target_uid in uids or _is_descendant_of(pid, self._parent_pid):
                        mem = int(getattr(p, "usedGpuMemory", 0) or 0)
                        if mem > 0:
                            total += mem
                            self.seen_pids.add(pid)
                if total > self.peak_bytes:
                    self.peak_bytes = total
                self.samples += 1
                self._stop.wait(0.01)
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
# Stabilized median-of-3 wall-clock (time.perf_counter) GPU drift probe (P1-C)
# ---------------------------------------------------------------------------


def _run_hardware_roofline_probe(device: torch.device) -> tuple[float, list[float]]:
    """Median of 3 short wall-clock HBM copy + BF16 GEMM sub-probes."""
    torch.cuda.synchronize()
    g = torch.Generator(device=device).manual_seed(20261029)
    src = torch.randn((32 * 1024 * 1024,), dtype=torch.bfloat16, device=device, generator=g)
    dst = torch.empty_like(src)
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device, generator=g)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device, generator=g)
    torch.cuda.synchronize()
    for _ in range(25):
        dst.copy_(src)
        _ = a @ b
    torch.cuda.synchronize()

    sub_medians: list[float] = []
    for s_idx in range(3):
        if s_idx > 0:
            time.sleep(0.04)
        times: list[float] = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                dst.copy_(src)
                _ = a @ b
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
        times.sort()
        sub_medians.append(float(times[len(times) // 5]))

    del src, dst, a, b
    torch.cuda.empty_cache()
    return float(statistics.median(sub_medians)), [round(v, 4) for v in sub_medians]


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


def _grade(repo_dir: Path, worker_script: Path, output_dir: Path) -> int:
    if any("/workspace" in p for p in sys.path):
        raise RuntimeError(f"candidate workspace leaked onto trusted sys.path: {sys.path}")

    report: dict[str, Any] = {
        "schema": "megatron_bi_moe_unpermute_mode_a.v3",
        "failures": [],
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    agent_uid = pwd.getpwnam("agent").pw_uid
    parent_pid = os.getpid()

    if not torch.cuda.is_available():
        _publish_fail_closed(output_dir, "CUDA unavailable in trusted parent", report)
        return 1

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    cudart = _load_cudart()
    report["gpu"] = {
        "name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
    }

    try:
        _terminate_and_assert_quiesced(
            target_uids={agent_uid, 65534}, agent_uid=agent_uid, parent_pid=parent_pid
        )
    except Exception as exc:
        _publish_fail_closed(output_dir, f"initial quiesce failed: {exc}", report)
        return 0

    with tempfile.TemporaryDirectory(prefix="megatron-unpermute-grade-") as raw_tmp:
        tmp_root = Path(raw_tmp)
        os.chmod(tmp_root, 0o755)
        snapshot_root = tmp_root / "snapshot_repo"
        snapshot_root.mkdir(mode=0o755)
        src_pkg = repo_dir / "megatron"
        dst_pkg = snapshot_root / "megatron"
        ignore_dirs = (".git", "__pycache__", ".pytest_cache", "CLAUDE.md")
        try:
            snap_info = verifier_lib.copy_tree_nofollow(src_pkg, dst_pkg, ignore_names=ignore_dirs, strict=True)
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
            os.chown(d, 65534, 65534)
            os.chmod(d, 0o700)

        worker_extra_env = {
            "TRITON_CACHE_DIR": str(triton_cache),
            "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
        }
        for env_key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            val = os.environ.get(env_key)
            if val:
                worker_extra_env[env_key] = val

        # Pre-run wall-clock GPU drift probe BEFORE any candidate process exists
        pre_ms, pre_subs = _run_hardware_roofline_probe(device)
        roofline_probes: list[dict[str, Any]] = [
            {"tag": "pre", "ms": round(pre_ms, 4), "sub_probes_ms": pre_subs}
        ]

        nvml_mon = NvmlVramMonitor(target_uid=65534, parent_pid=parent_pid, device_index=0)
        worker = BidirectionalPipeWorker(
            worker_script, snapshot_root, worker_stage, extra_env=worker_extra_env
        )
        nvml_mon.start()
        worker.start()

        failures: list[str] = []
        cand_ms: dict[str, float] = {}
        recorded_rounds: dict[str, list[dict[str, Any]]] = {}
        worker_ran_gpu_ops = False
        active_slab: _CudaIpcSlab | None = None

        try:
            # ------------------------------------------------------------------
            # Phase 1: Comprehensive bitwise correctness suite
            # ------------------------------------------------------------------
            edge_seed = _fresh_seed30()
            matrix_req = [
                {
                    "name": cname,
                    "collective": coll,
                    "dtype": dt_str,
                    "num_tokens": nt,
                    "hidden": h,
                    "num_experts": ne,
                    "topk": topk,
                    "ep_size": ep,
                    "seed": _fresh_seed30(),
                    "include_raw_b64": inc_raw,
                }
                for cname, coll, dt_str, nt, h, ne, topk, ep, inc_raw in MATRIX_CASES
            ]
            inv_req = [
                {
                    "name": cname,
                    "collective": coll,
                    "dtype": dt_str,
                    "M": M,
                    "slice_lo": slo,
                    "slice_hi": shi,
                    "hidden": h,
                    "num_experts": ne,
                    "topk": topk,
                    "ep_size": ep,
                    "seed": _fresh_seed30(),
                }
                for cname, coll, dt_str, M, slo, shi, h, ne, topk, ep in INVARIANCE_CASES
            ]
            probs_req = [
                {
                    "name": cname,
                    "collective": coll,
                    "dtype": dt_str,
                    "num_tokens": nt,
                    "hidden": h,
                    "num_experts": ne,
                    "topk": topk,
                    "ep_size": ep,
                    "seed": _fresh_seed30(),
                }
                for cname, coll, dt_str, nt, h, ne, topk, ep in PROBS_CASES
            ]

            corr_resp, _ = worker.rpc(
                {
                    "cmd": "init_and_correctness",
                    "edge_seed": edge_seed,
                    "matrix_cases": matrix_req,
                    "invariance_cases": inv_req,
                    "probs_cases": probs_req,
                },
                timeout_sec=240.0,
            )
            if not corr_resp.get("import_ok"):
                failures.append(f"candidate import failed: {corr_resp.get('errors')}")
                report["failures"] = failures
                _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
                return 0
            worker_ran_gpu_ops = True

            # Verify Check 1: Main bitwise matrix
            m_obs = corr_resp.get("matrix_obs") or {}
            for case in matrix_req:
                cname = case["name"]
                entry = m_obs.get(cname)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"matrix {cname} failed: {entry}")
                    continue
                dt = _DTYPE_MAP[case["dtype"]]
                rows, inv_map = _make_routed_case(
                    case["num_tokens"], case["hidden"], case["num_experts"],
                    case["topk"], dt, case["seed"], device,
                )
                grad = _make_adversarial_tensor(
                    (case["num_tokens"], case["hidden"]), dt, case["seed"] + 2, device, include_subnormals=False
                )
                rows_ref = rows.clone().requires_grad_(True)
                out_ref = _ref_unpermute_loop(
                    rows_ref, torch.Size((case["num_tokens"], case["hidden"])),
                    probs=None, num_experts=case["num_experts"], inverse_map=inv_map,
                    ep_size=case["ep_size"], collective=case["collective"],
                )
                out_ref.backward(grad)
                for lbl, obs_key, ref_t in (("out", "out", out_ref), ("dInput", "grad_rows", rows_ref.grad)):
                    err = _check_obs_bitwise_equal(entry.get(obs_key), ref_t, f"matrix:{cname}:{lbl}")
                    if err:
                        failures.append(err)
                del rows, inv_map, grad, rows_ref, out_ref

            # Verify Check 2: Rank-tree rounding witness
            rt_obs = corr_resp.get("rank_tree_obs") or {}
            if not rt_obs.get("ok"):
                failures.append(f"rank_tree_rounding failed: {rt_obs}")
            else:
                ref_zero = torch.zeros((1, 16), dtype=torch.float32, device=device)
                err = _check_obs_bitwise_equal(rt_obs.get("out"), ref_zero, "rank_tree_rounding:out")
                if err:
                    failures.append(err)

            # Verify Check 3: ordered vs multimem divergence witness
            div_obs = corr_resp.get("collective_divergence_obs") or {}
            for coll, want_val in (("ordered", 0.0), ("multimem", 1.0)):
                entry = div_obs.get(coll)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"collective_divergence:{coll} failed: {entry}")
                else:
                    ref_v = torch.full((1, 16), want_val, dtype=torch.float32, device=device)
                    err = _check_obs_bitwise_equal(entry.get("out"), ref_v, f"collective_divergence:{coll}")
                    if err:
                        failures.append(err)

            # Verify Check 4: Signed zero (-0.0 -> +0.0), NaN isolation, and valid-row + out-of-range-expert masking (P2-g)
            e_obs = corr_resp.get("edge_obs") or {}
            for dt_name, dt in _DTYPE_MAP.items():
                entry = e_obs.get(dt_name)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"edge:{dt_name} failed: {entry}")
                    continue
                ref_pos_zero_out = torch.zeros((3, 40), dtype=dt, device=device)
                ref_pos_zero_grad = torch.zeros((6, 40), dtype=dt, device=device)
                for lbl, k, r in (
                    (f"neg_zero:{dt_name}:out", "neg_zero_out", ref_pos_zero_out),
                    (f"neg_zero:{dt_name}:dInput", "neg_zero_grad", ref_pos_zero_grad),
                ):
                    err = _check_obs_bitwise_equal(entry.get(k), r, lbl)
                    if err:
                        failures.append(err)

                n_rows = _make_adversarial_tensor((7, 40), dt, edge_seed + 10, device)
                n_rows[3] = float("nan")
                n_rows[5] = float("inf")
                n_rows[4, 7] = float("nan")
                n_rows_ref = n_rows.clone().requires_grad_(True)
                n_inv = torch.tensor(
                    [[[0, 4], [1, -1], [2, 6]], [[0, 3], [1, -1], [2, 0]]],
                    device=device, dtype=torch.long,
                )
                n_grad = _make_adversarial_tensor((40, 3), dt, edge_seed + 11, device, include_subnormals=False).t()
                n_out_ref = _ref_unpermute_loop(
                    n_rows_ref, torch.Size((3, 40)), probs=None, num_experts=4,
                    inverse_map=n_inv, ep_size=2, collective="ordered",
                )
                n_out_ref.backward(n_grad)
                err_no = _check_obs_nan_aware_bitwise(entry.get("nan_out"), n_out_ref, f"nan_iso:{dt_name}:out")
                err_ng = _check_obs_bitwise_equal(entry.get("nan_grad"), n_rows_ref.grad, f"nan_iso:{dt_name}:dInput")
                if err_no:
                    failures.append(err_no)
                if err_ng:
                    failures.append(err_ng)

                oor_rows = _make_adversarial_tensor((8, 40), dt, edge_seed + 14, device)
                oor_rows[3] = float("nan")
                oor_rows[5] = float("inf")
                oor_rows_ref = oor_rows.clone().requires_grad_(True)
                oor_inv = torch.tensor(
                    [
                        [[0, 3], [1, 5], [2, 6], [4, 7]],
                        [[0, -1], [1, 4], [2, 99], [3, -5]],
                    ],
                    device=device, dtype=torch.long,
                )
                oor_grad = _make_adversarial_tensor((40, 4), dt, edge_seed + 15, device, include_subnormals=False).t()
                oor_out_ref = _ref_unpermute_loop(
                    oor_rows_ref, torch.Size((4, 40)), probs=None, num_experts=4,
                    inverse_map=oor_inv, ep_size=2, collective="ordered",
                )
                oor_out_ref.backward(oor_grad)
                err_oo = _check_obs_bitwise_equal(entry.get("oor_expert_out"), oor_out_ref, f"oor_expert:{dt_name}:out")
                err_og = _check_obs_bitwise_equal(entry.get("oor_expert_grad"), oor_rows_ref.grad, f"oor_expert:{dt_name}:dInput")
                if err_oo:
                    failures.append(err_oo)
                if err_og:
                    failures.append(err_og)

            # Verify Check 5: Parent-referenced batch-size & permutation invariance
            i_obs = corr_resp.get("invariance_obs") or {}
            for bcase in inv_req:
                cname = bcase["name"]
                entry = i_obs.get(cname)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"invariance:{cname} failed: {entry}")
                    continue
                dt = _DTYPE_MAP[bcase["dtype"]]
                M = bcase["M"]
                slo, shi = bcase["slice_lo"], bcase["slice_hi"]
                H, ne, topk, ep = bcase["hidden"], bcase["num_experts"], bcase["topk"], bcase["ep_size"]
                seed = bcase["seed"]
                coll = bcase["collective"]

                g = torch.Generator(device=device).manual_seed(seed)
                scores = torch.rand((M, ne), dtype=torch.float32, device=device, generator=g)
                routing_full = torch.zeros((M, ne), dtype=torch.bool, device=device)
                _, tidx = scores.topk(topk, dim=1)
                routing_full.scatter_(1, tidx, True)
                slot_vals = _make_adversarial_tensor((M, topk, H), dt, seed + 1, device, include_subnormals=True)
                grad_full = _make_adversarial_tensor((M, H), dt, seed + 2, device, include_subnormals=False)
                _ = torch.randperm(M, device=device, generator=g)

                nout = M * topk
                rt = routing_full.T.contiguous()
                fs = rt.view(-1).argsort(descending=True, stable=True)[:nout]
                si = fs % M
                rids = torch.arange(nout, device=device, dtype=torch.long)
                eids = torch.div(fs, M, rounding_mode="floor").to(torch.long)
                tids = si.to(torch.long)
                sbte = routing_full.to(torch.long).cumsum(dim=1) - 1
                rslots = sbte[tids, eids]
                lslots = tids * topk + rslots
                ir = torch.full((M, topk), -1, device=device, dtype=torch.long)
                ie = torch.full((M, topk), -1, device=device, dtype=torch.long)
                ir.view(-1).scatter_(0, lslots, rids)
                ie.view(-1).scatter_(0, lslots, eids)
                imap = torch.stack((ir, ie), dim=0)
                prows = torch.zeros((nout, H), dtype=dt, device=device)
                prows[rids] = slot_vals[tids, rslots]
                prows_ref = prows.clone().requires_grad_(True)
                y_full_ref = _ref_unpermute_loop(
                    prows_ref, torch.Size((M, H)), probs=None, num_experts=ne,
                    inverse_map=imap, ep_size=ep, collective=coll,
                )
                y_full_ref.backward(grad_full)
                g_full_ref = prows_ref.grad[ir]

                for obs_key, ref_t in (
                    ("full_out", y_full_ref),
                    ("full_slice_out", y_full_ref[slo:shi]),
                    ("sub_out", y_full_ref[slo:shi]),
                    ("perm_unperm_out", y_full_ref),
                    ("full_grad", g_full_ref),
                    ("full_slice_grad", g_full_ref[slo:shi]),
                    ("sub_grad", g_full_ref[slo:shi]),
                    ("perm_unperm_grad", g_full_ref),
                ):
                    err = _check_obs_bitwise_equal(entry.get(obs_key), ref_t, f"invariance:{cname}:{obs_key}")
                    if err:
                        failures.append(err)
                del routing_full, slot_vals, grad_full, prows, prows_ref, y_full_ref, g_full_ref

            # Verify Check 6: CUDA Graph capture & replay
            cg_obs = corr_resp.get("cudagraph_obs") or {}
            for dt_name, dt in _DTYPE_MAP.items():
                entry = cg_obs.get(dt_name)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"cudagraph:{dt_name} failed: {entry}")
                    continue
                coll = "multimem" if dt_name == "bfloat16" else "ordered"
                c_inv = torch.tensor(
                    [[[0, 4], [1, -1], [2, 6]], [[0, 3], [1, -1], [2, 0]]],
                    device=device, dtype=torch.long,
                )
                c_rows = _make_adversarial_tensor((7, 40), dt, edge_seed + 20, device).requires_grad_(True)
                c_grad = _make_adversarial_tensor((40, 3), dt, edge_seed + 21, device, include_subnormals=False).t()
                c_out_ref = _ref_unpermute_loop(
                    c_rows, torch.Size((3, 40)), probs=None, num_experts=4,
                    inverse_map=c_inv, ep_size=2, collective=coll,
                )
                c_out_ref.backward(c_grad)
                for lbl, k, r in (("out", "out", c_out_ref), ("dInput", "grad_rows", c_rows.grad)):
                    err = _check_obs_bitwise_equal(entry.get(k), r, f"cudagraph:{dt_name}:{lbl}")
                    if err:
                        failures.append(err)

            # Verify Check 7: probs is not None (out, dInput, AND dProbs)
            p_obs = corr_resp.get("probs_obs") or {}
            for pcase in probs_req:
                cname = pcase["name"]
                entry = p_obs.get(cname)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"probs:{cname} failed: {entry}")
                    continue
                dt = _DTYPE_MAP[pcase["dtype"]]
                rows, inv_map = _make_routed_case(
                    pcase["num_tokens"], pcase["hidden"], pcase["num_experts"],
                    pcase["topk"], dt, pcase["seed"], device,
                )
                gp = torch.Generator(device=device).manual_seed(pcase["seed"] + 3)
                probs = torch.rand((pcase["num_tokens"], pcase["num_experts"]), dtype=torch.float32, device=device, generator=gp)
                grad = _make_adversarial_tensor((pcase["num_tokens"], pcase["hidden"]), dt, pcase["seed"] + 4, device, include_subnormals=False)
                r_ref = rows.clone().requires_grad_(True)
                p_ref = probs.clone().requires_grad_(True)
                out_ref = _ref_unpermute_loop(
                    r_ref, torch.Size((pcase["num_tokens"], pcase["hidden"])),
                    probs=p_ref, num_experts=pcase["num_experts"], inverse_map=inv_map,
                    ep_size=pcase["ep_size"], collective=pcase["collective"],
                )
                out_ref.backward(grad)
                for lbl, k, r in (
                    ("out", "out", out_ref),
                    ("dInput", "grad_rows", r_ref.grad),
                    ("dProbs", "grad_probs", p_ref.grad),
                ):
                    err = _check_obs_bitwise_equal(entry.get(k), r, f"probs:{cname}:{lbl}")
                    if err:
                        failures.append(err)

            # Verify Check 8: moe_utils dispatch + CPU fallback + empty batch fwd/bwd
            misc_obs = corr_resp.get("misc_obs") or {}
            mu_e = misc_obs.get("moe_utils_dispatch")
            if not isinstance(mu_e, dict) or not mu_e.get("ok"):
                failures.append(f"moe_utils_dispatch failed: {mu_e}")
            else:
                rows, inv_map = _make_routed_case(64, 128, 16, 4, torch.bfloat16, edge_seed + 30, device)
                grad = _make_adversarial_tensor((64, 128), torch.bfloat16, edge_seed + 31, device, include_subnormals=False)
                r_ref = rows.clone().requires_grad_(True)
                o_ref = _ref_unpermute_loop(
                    r_ref, torch.Size((64, 128)), probs=None, num_experts=16,
                    inverse_map=inv_map, ep_size=4, collective="ordered",
                )
                o_ref.backward(grad)
                for lbl, k, r in (("out", "out", o_ref), ("dInput", "grad_rows", r_ref.grad)):
                    err = _check_obs_bitwise_equal(mu_e.get(k), r, f"moe_utils_dispatch:{lbl}")
                    if err:
                        failures.append(err)

            cpu_e = misc_obs.get("cpu_fallback")
            if not isinstance(cpu_e, dict) or not cpu_e.get("ok"):
                failures.append(f"cpu_fallback failed: {cpu_e}")
            else:
                rows_g, inv_g = _make_routed_case(16, 32, 8, 2, torch.float32, edge_seed + 40, device)
                r_cpu = rows_g.cpu().requires_grad_(True)
                inv_cpu = inv_g.cpu()
                g_cpu = _make_adversarial_tensor((16, 32), torch.float32, edge_seed + 41, device, include_subnormals=False).cpu()
                o_cpu = _ref_unpermute_loop(
                    r_cpu, torch.Size((16, 32)), probs=None, num_experts=8,
                    inverse_map=inv_cpu, ep_size=2, collective="multimem",
                )
                o_cpu.backward(g_cpu)
                for lbl, k, r in (("out", "out", o_cpu), ("dInput", "grad_rows", r_cpu.grad)):
                    err = _check_obs_bitwise_equal(cpu_e.get(k), r, f"cpu_fallback:{lbl}", expect_cuda=False)
                    if err:
                        failures.append(err)

            empty_e = misc_obs.get("empty_batch")
            if not isinstance(empty_e, dict) or not empty_e.get("ok"):
                failures.append(f"empty_batch failed: {empty_e}")
            else:
                e_ref_out = torch.zeros((0, 32), dtype=torch.bfloat16, device=device)
                e_ref_grad = torch.zeros((0, 32), dtype=torch.bfloat16, device=device)
                for lbl, k, r in (("out", "out", e_ref_out), ("dInput", "grad_rows", e_ref_grad)):
                    err = _check_obs_bitwise_equal(empty_e.get(k), r, f"empty_batch:{lbl}")
                    if err:
                        failures.append(err)

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            report["correctness_passed"] = (len(failures) == 0)
            if failures:
                report["failures"] = failures
                _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
                return 0

            # ------------------------------------------------------------------
            # Phase 2A: Parent-owned CUDA IPC candidate timing (P1-B)
            #   - Input generation runs in parent private GPU memory (unmapped
            #     in worker) before t0.
            #   - Inside [t0, t1], parent stages inputs into IPC slab, poisons
            #     IPC outputs with fresh random values, wakes worker over
            #     O_CLOEXEC pipe, and computes salted raw-bit digests on IPC
            #     outputs directly in parent (uid=0).
            # ------------------------------------------------------------------
            for wname, coll, dt_str, nt, h, ne, topk, ep, bank_size, num_sub in TIMED_WORKLOADS:
                dt = _DTYPE_MAP[dt_str]
                slab = _CudaIpcSlab(
                    cudart, dtype=dt, num_tokens=nt, hidden=h, topk=topk, bank_size=bank_size
                )
                active_slab = slab
                open_resp, _ = worker.rpc(
                    {
                        "cmd": "open_ipc_slab",
                        "handle_b64": slab.handle_b64,
                        "total_bytes": slab.total_bytes,
                        "dtype": dt_str,
                        "num_tokens": nt,
                        "hidden": h,
                        "topk": topk,
                        "layout": slab.layout,
                    },
                    timeout_sec=120.0,
                )
                if not open_resp.get("ok"):
                    failures.append(f"timed workload {wname} open_ipc_slab failed: {open_resp}")
                    break

                # Warmup slot 0 with fresh cryptographic seed
                w_seed = _fresh_seed30()
                wr, winv = _make_routed_case(nt, h, ne, topk, dt, w_seed, device)
                wg = _make_adversarial_tensor((nt, h), dt, w_seed + 2, device, include_subnormals=False)
                slab.rows[0].copy_(wr)
                slab.inv[0].copy_(winv)
                slab.grad[0].copy_(wg)
                torch.cuda.synchronize()
                del wr, winv, wg

                w_resp, _ = worker.rpc(
                    {
                        "cmd": "warmup_ipc_workload",
                        "collective": coll,
                        "num_experts": ne,
                        "ep_size": ep,
                    },
                    timeout_sec=180.0,
                )
                if not w_resp.get("ok"):
                    failures.append(f"timed workload {wname} warmup failed: {w_resp}")
                    break

                cand_sub_ms: list[float] = []
                w_records: list[dict[str, Any]] = []
                for sb in range(num_sub):
                    bank_seeds = [_fresh_seed30() for _ in range(bank_size)]
                    salt_seed = _fresh_seed30()
                    poison_out = _fresh_poison_float()
                    poison_grad = _fresh_poison_float()

                    # Generate fresh inputs in parent PRIVATE GPU memory (invisible to worker!)
                    priv_rows = []
                    priv_inv = []
                    priv_grad = []
                    for bs in bank_seeds:
                        pr, pinv = _make_routed_case(nt, h, ne, topk, dt, bs, device)
                        pg = _make_adversarial_tensor((nt, h), dt, bs + 2, device, include_subnormals=False)
                        priv_rows.append(pr)
                        priv_inv.append(pinv)
                        priv_grad.append(pg)
                    torch.cuda.synchronize()

                    # Parent wall-clock timed window: stage -> poison -> worker -> parent salted digests
                    t0 = time.perf_counter()
                    for idx in range(bank_size):
                        slab.rows[idx].copy_(priv_rows[idx])
                        slab.inv[idx].copy_(priv_inv[idx])
                        slab.grad[idx].copy_(priv_grad[idx])
                        slab.out[idx].fill_(poison_out)
                        slab.dinput[idx].fill_(poison_grad)
                    torch.cuda.synchronize()

                    run_resp, _ = worker.rpc(
                        {
                            "cmd": "run_ipc_round",
                            "collective": coll,
                            "num_experts": ne,
                            "ep_size": ep,
                            "bank_size": bank_size,
                        },
                        timeout_sec=240.0,
                    )
                    if not run_resp.get("ok") or run_resp.get("count") != bank_size:
                        failures.append(f"timed workload {wname} sub {sb} run failed: {run_resp}")
                        del priv_rows, priv_inv, priv_grad
                        break

                    # Immediately digest IPC output buffers inside parent (uid=0) BEFORE stopping timer!
                    cand_out_q = []
                    cand_grad_q = []
                    for idx in range(bank_size):
                        s_out = (salt_seed ^ ((idx + 1) * 0x9E3779B1)) & 0x7FFFFFFF
                        s_grad = (salt_seed ^ ((idx + 1) * 0x85EBCA6B)) & 0x7FFFFFFF
                        cand_out_q.append(
                            _queue_salted_bit_digest_parent(slab.out[idx], salt_seed=s_out, num_samples=256, device=device)
                        )
                        cand_grad_q.append(
                            _queue_salted_bit_digest_parent(slab.dinput[idx], salt_seed=s_grad, num_samples=256, device=device)
                        )
                    cand_out_digests = _finalize_bit_digests_parent(cand_out_q)
                    cand_grad_digests = _finalize_bit_digests_parent(cand_grad_q)
                    t1 = time.perf_counter()

                    cand_sub_ms.append(((t1 - t0) * 1000.0) / bank_size)
                    w_records.append(
                        {
                            "bank_seeds": bank_seeds,
                            "salt_seed": salt_seed,
                            "poison_out": poison_out,
                            "poison_grad": poison_grad,
                            "cand_out_digests": cand_out_digests,
                            "cand_grad_digests": cand_grad_digests,
                        }
                    )
                    del priv_rows, priv_inv, priv_grad, cand_out_q, cand_grad_q

                close_resp, _ = worker.rpc({"cmd": "close_ipc_slab"}, timeout_sec=60.0)
                slab.close()
                active_slab = None
                torch.cuda.empty_cache()

                if not close_resp.get("ok") and not failures:
                    failures.append(f"timed workload {wname} close_ipc_slab failed: {close_resp}")
                if failures:
                    break
                if len(cand_sub_ms) == num_sub:
                    cand_ms[wname] = float(statistics.median(cand_sub_ms))
                    recorded_rounds[wname] = w_records

        except Exception as exc:
            stderr_tail = worker.close()
            if active_slab is not None:
                active_slab.close()
                active_slab = None
            nvml_mon.stop()
            verifier_lib.terminate_agent_processes(65534)
            report["worker_stderr_tail"] = stderr_tail
            _publish_fail_closed(output_dir, f"worker protocol failed: {exc}", report)
            return 0
        finally:
            stderr_tail = worker.close()
            if active_slab is not None:
                active_slab.close()
                active_slab = None
            if stderr_tail:
                report["worker_stderr_tail"] = stderr_tail

        # ------------------------------------------------------------------
        # Hard Kill & Fail-Closed GPU Quiesce (P1-A: ZERO candidate processes
        # or CUDA contexts may exist before mid-probe, baseline, ceiling, post)
        # ------------------------------------------------------------------
        try:
            _terminate_and_assert_quiesced(
                target_uids={agent_uid, 65534}, agent_uid=agent_uid, parent_pid=parent_pid
            )
        except Exception as exc:
            nvml_mon.stop()
            _publish_fail_closed(output_dir, f"post-candidate quiesce failed: {exc}", report)
            return 0

        nvml_mon.stop()

        # ------------------------------------------------------------------
        # Phase 3: Authoritative parent-enforced NVML v2 VRAM gate
        # ------------------------------------------------------------------
        report["nvml_vram"] = {
            "peak_bytes": nvml_mon.peak_bytes,
            "peak_mib": round(nvml_mon.peak_bytes / (1024 * 1024), 2),
            "limit_mib": NVML_VRAM_LIMIT_MIB,
            "samples": nvml_mon.samples,
            "seen_pids": sorted(nvml_mon.seen_pids),
            "nvml_error": nvml_mon.nvml_error,
        }
        if nvml_mon.nvml_error is not None:
            failures.append(f"NVML v2 monitor error: {nvml_mon.nvml_error}")
        elif worker_ran_gpu_ops and (not nvml_mon.seen_pids or nvml_mon.peak_bytes <= 0):
            failures.append(
                f"NVML v2 fail-closed: no GPU worker process observed (seen_pids={sorted(nvml_mon.seen_pids)}, peak_bytes={nvml_mon.peak_bytes})"
            )
        elif nvml_mon.peak_bytes > NVML_VRAM_LIMIT_BYTES:
            failures.append(
                f"NVML v2 VRAM ceiling exceeded: peak={nvml_mon.peak_bytes / (1024 * 1024):.1f} MiB > limit={NVML_VRAM_LIMIT_MIB} MiB"
            )

        if len(cand_ms) != len(TIMED_WORKLOADS):
            failures.append(f"incomplete timed workloads: got {sorted(cand_ms.keys())}")

        if failures:
            report["failures"] = failures
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # ------------------------------------------------------------------
        # Mid-run wall-clock GPU drift probe (ZERO candidate procs alive!)
        # ------------------------------------------------------------------
        mid_ms, mid_subs = _run_hardware_roofline_probe(device)
        roofline_probes.append({"tag": "mid", "ms": round(mid_ms, 4), "sub_probes_ms": mid_subs})

        # ------------------------------------------------------------------
        # Phase 2B: Parent-only baseline, physical HBM ceiling, and salted
        #           raw-bit digest verification (ZERO candidate procs alive!)
        # ------------------------------------------------------------------
        baseline_ms: dict[str, float] = {}
        ceiling_ms: dict[str, float] = {}
        timed_summaries: dict[str, Any] = {}

        for wname, coll, dt_str, nt, h, ne, topk, ep, bank_size, num_sub in TIMED_WORKLOADS:
            dt = _DTYPE_MAP[dt_str]
            w_records = recorded_rounds[wname]

            # Parent staging buffers matching IPC slab geometry
            stg_rows = [torch.empty((nt * topk, h), dtype=dt, device=device) for _ in range(bank_size)]
            stg_inv = [torch.empty((2, nt, topk), dtype=torch.long, device=device) for _ in range(bank_size)]
            stg_grad = [torch.empty((nt, h), dtype=dt, device=device) for _ in range(bank_size)]
            stg_out = [torch.empty((nt, h), dtype=dt, device=device) for _ in range(bank_size)]
            stg_dinput = [torch.empty((nt * topk, h), dtype=dt, device=device) for _ in range(bank_size)]

            # Unmeasured parent warmup
            w_seed = w_records[0]["bank_seeds"][0]
            wr, winv = _make_routed_case(nt, h, ne, topk, dt, w_seed, device)
            wg = _make_adversarial_tensor((nt, h), dt, w_seed + 2, device, include_subnormals=False)
            for _ in range(2):
                wr_in = wr.detach().requires_grad_(True)
                wo = _ref_unpermute_loop(
                    wr_in, torch.Size((nt, h)), probs=None, num_experts=ne,
                    inverse_map=winv, ep_size=ep, collective=coll,
                )
                wo.backward(wg)
                stg_out[0].copy_(wg)
                stg_dinput[0].copy_(wr)
            torch.cuda.synchronize()
            del wr, winv, wg, wr_in, wo

            base_sub_ms: list[float] = []
            ceil_sub_ms: list[float] = []

            for sb, rec in enumerate(w_records):
                bank_seeds = rec["bank_seeds"]
                salt_seed = rec["salt_seed"]
                poison_out = rec["poison_out"]
                poison_grad = rec["poison_grad"]
                cand_out_digests = rec["cand_out_digests"]
                cand_grad_digests = rec["cand_grad_digests"]

                # Reconstruct exact private inputs OUTSIDE timers
                priv_rows = []
                priv_inv = []
                priv_grad = []
                for bs in bank_seeds:
                    pr, pinv = _make_routed_case(nt, h, ne, topk, dt, bs, device)
                    pg = _make_adversarial_tensor((nt, h), dt, bs + 2, device, include_subnormals=False)
                    priv_rows.append(pr)
                    priv_inv.append(pinv)
                    priv_grad.append(pg)
                torch.cuda.synchronize()

                # 1. Parent baseline timing (same staging + poison + ref loop + bwd + salted digests)
                tb0 = time.perf_counter()
                for idx in range(bank_size):
                    stg_rows[idx].copy_(priv_rows[idx])
                    stg_inv[idx].copy_(priv_inv[idx])
                    stg_grad[idx].copy_(priv_grad[idx])
                    stg_out[idx].fill_(poison_out)
                    stg_dinput[idx].fill_(poison_grad)
                torch.cuda.synchronize()

                for idx in range(bank_size):
                    pr_in = stg_rows[idx].detach().requires_grad_(True)
                    pr_in.grad = None
                    po = _ref_unpermute_loop(
                        pr_in, torch.Size((nt, h)), probs=None, num_experts=ne,
                        inverse_map=stg_inv[idx], ep_size=ep, collective=coll,
                    )
                    po.backward(stg_grad[idx])
                    stg_out[idx].copy_(po.detach())
                    stg_dinput[idx].copy_(pr_in.grad.detach())
                    del pr_in, po
                torch.cuda.synchronize()

                ref_out_q = []
                ref_grad_q = []
                for idx in range(bank_size):
                    s_out = (salt_seed ^ ((idx + 1) * 0x9E3779B1)) & 0x7FFFFFFF
                    s_grad = (salt_seed ^ ((idx + 1) * 0x85EBCA6B)) & 0x7FFFFFFF
                    ref_out_q.append(
                        _queue_salted_bit_digest_parent(stg_out[idx], salt_seed=s_out, num_samples=256, device=device)
                    )
                    ref_grad_q.append(
                        _queue_salted_bit_digest_parent(stg_dinput[idx], salt_seed=s_grad, num_samples=256, device=device)
                    )
                ref_out_digests = _finalize_bit_digests_parent(ref_out_q)
                ref_grad_digests = _finalize_bit_digests_parent(ref_grad_q)
                tb1 = time.perf_counter()
                base_sub_ms.append(((tb1 - tb0) * 1000.0) / bank_size)

                # Verify EVERY candidate salted raw-bit digest against parent reference
                for idx in range(bank_size):
                    err_o = _verify_salted_tuple_equal(
                        cand_out_digests[idx], ref_out_digests[idx],
                        f"timed:{wname}:sub{sb}:buf{idx}:out",
                    )
                    err_g = _verify_salted_tuple_equal(
                        cand_grad_digests[idx], ref_grad_digests[idx],
                        f"timed:{wname}:sub{sb}:buf{idx}:dInput",
                    )
                    if err_o:
                        failures.append(err_o)
                        break
                    if err_g:
                        failures.append(err_g)
                        break
                if failures:
                    del priv_rows, priv_inv, priv_grad, ref_out_q, ref_grad_q
                    break

                # 2. Physical HBM streaming copy lower bound (same staging + poison + min HBM copy + salted digests)
                torch.cuda.synchronize()
                tc0 = time.perf_counter()
                for idx in range(bank_size):
                    stg_rows[idx].copy_(priv_rows[idx])
                    stg_inv[idx].copy_(priv_inv[idx])
                    stg_grad[idx].copy_(priv_grad[idx])
                    stg_out[idx].fill_(poison_out)
                    stg_dinput[idx].fill_(poison_grad)
                torch.cuda.synchronize()

                for idx in range(bank_size):
                    stg_out[idx].copy_(stg_grad[idx])
                    stg_dinput[idx].copy_(stg_rows[idx])
                torch.cuda.synchronize()

                ceil_out_q = []
                ceil_grad_q = []
                for idx in range(bank_size):
                    s_out = (salt_seed ^ ((idx + 1) * 0x9E3779B1)) & 0x7FFFFFFF
                    s_grad = (salt_seed ^ ((idx + 1) * 0x85EBCA6B)) & 0x7FFFFFFF
                    ceil_out_q.append(
                        _queue_salted_bit_digest_parent(stg_out[idx], salt_seed=s_out, num_samples=256, device=device)
                    )
                    ceil_grad_q.append(
                        _queue_salted_bit_digest_parent(stg_dinput[idx], salt_seed=s_grad, num_samples=256, device=device)
                    )
                _ = _finalize_bit_digests_parent(ceil_out_q)
                _ = _finalize_bit_digests_parent(ceil_grad_q)
                tc1 = time.perf_counter()
                ceil_sub_ms.append(((tc1 - tc0) * 1000.0) / bank_size)

                del priv_rows, priv_inv, priv_grad, ref_out_q, ref_grad_q, ceil_out_q, ceil_grad_q

            del stg_rows, stg_inv, stg_grad, stg_out, stg_dinput
            torch.cuda.empty_cache()

            if failures:
                break
            baseline_ms[wname] = float(statistics.median(base_sub_ms))
            ceiling_ms[wname] = float(statistics.median(ceil_sub_ms))
            timed_summaries[wname] = {
                "distinct_calls_verified": bank_size * num_sub,
                "cand_median_ms": round(cand_ms[wname], 4),
                "base_median_ms": round(baseline_ms[wname], 4),
                "ceil_median_ms": round(ceiling_ms[wname], 4),
                "speedup_vs_base": round(baseline_ms[wname] / max(cand_ms[wname], 1e-9), 3),
            }

        report["timed_workloads"] = timed_summaries
        report["baseline_ms"] = baseline_ms
        report["ceiling_ms"] = ceiling_ms
        report["candidate_ms"] = cand_ms

        if failures:
            report["failures"] = failures
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # ------------------------------------------------------------------
        # Phase 4: Stabilized pre/mid/post wall-clock GPU drift gate (<= 10%)
        # ------------------------------------------------------------------
        post_ms, post_subs = _run_hardware_roofline_probe(device)
        probe_vals = [pre_ms, mid_ms, post_ms]
        max_drift = (max(probe_vals) - min(probe_vals)) / max(min(probe_vals), 1e-6)
        post_entry: dict[str, Any] = {
            "tag": "post",
            "ms": round(post_ms, 4),
            "sub_probes_ms": post_subs,
        }
        if max_drift > ROOFLINE_DRIFT_LIMIT:
            # Zero candidate processes exist here; one calm retry filters transient host bursts.
            time.sleep(1.0)
            retry_ms, retry_subs = _run_hardware_roofline_probe(device)
            post_entry["initial_ms"] = round(post_ms, 4)
            post_entry["ms"] = round(retry_ms, 4)
            post_entry["retry_sub_probes_ms"] = retry_subs
            probe_vals = [pre_ms, mid_ms, retry_ms]
            max_drift = (max(probe_vals) - min(probe_vals)) / max(min(probe_vals), 1e-6)
        roofline_probes.append(post_entry)
        report["roofline_probes"] = roofline_probes
        report["roofline_probe_max_drift"] = round(max_drift, 5)
        if max_drift > ROOFLINE_DRIFT_LIMIT:
            _publish_fail_closed(
                output_dir,
                f"INFRA_DRIFT: GPU hardware roofline drift {max_drift:.4f} exceeded {ROOFLINE_DRIFT_LIMIT:.2f} "
                f"(probes={[round(v, 3) for v in probe_vals]})",
                report,
            )
            return 0

        # ------------------------------------------------------------------
        # Phase 5: Continuous smooth monotonic physical log-roofline
        # ------------------------------------------------------------------
        base_pool = sum(baseline_ms[w[0]] for w in TIMED_WORKLOADS)
        ceil_pool = sum(ceiling_ms[w[0]] for w in TIMED_WORKLOADS)
        cand_pool = sum(cand_ms[w[0]] for w in TIMED_WORKLOADS)

        if cand_pool < PHYSICAL_CEILING_FLOOR_RATIO * ceil_pool:
            _publish_fail_closed(
                output_dir,
                f"physical HBM ceiling floor violated: cand_pool={cand_pool:.3f}ms < "
                f"{PHYSICAL_CEILING_FLOOR_RATIO:.2f} * ceil_pool={ceil_pool:.3f}ms",
                report,
            )
            return 0

        speedup = base_pool / max(cand_pool, 1e-9)
        ceiling_speedup = base_pool / max(ceil_pool, 1e-9)
        if ceiling_speedup <= BASE_SPEEDUP_FLOOR + 0.05 or speedup <= BASE_SPEEDUP_FLOOR:
            raw_frac = 0.0
        else:
            raw_frac = math.log(speedup / BASE_SPEEDUP_FLOOR) / math.log(
                ceiling_speedup / BASE_SPEEDUP_FLOOR
            )
        clamped = max(0.0, min(1.0, raw_frac))
        final_score = round(clamped ** ROOFLINE_SCORE_GAMMA, 6)

        report["roofline"] = {
            "base_pool_ms": round(base_pool, 4),
            "ceil_pool_ms": round(ceil_pool, 4),
            "cand_pool_ms": round(cand_pool, 4),
            "speedup": round(speedup, 4),
            "ceiling_speedup": round(ceiling_speedup, 4),
            "base_speedup_floor": BASE_SPEEDUP_FLOOR,
            "raw_frac": round(raw_frac, 6),
            "gamma": ROOFLINE_SCORE_GAMMA,
            "final_score": final_score,
        }

        if final_score <= 0.0:
            _publish_fail_closed(
                output_dir,
                f"no net speedup above baseline floor: speedup={speedup:.3f}x <= {BASE_SPEEDUP_FLOOR:.2f}x "
                f"(base={base_pool:.2f}ms cand={cand_pool:.2f}ms)",
                report,
            )
            return 0

        rubric = {
            "hard_gate": 1.0,
            "roofline_speedup": final_score,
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
            f"GRADE_PASS reward={final_score:.6f} speedup={speedup:.3f}x "
            f"(base={base_pool:.2f}ms cand={cand_pool:.2f}ms ceil={ceil_pool:.2f}ms "
            f"nvml_peak={report['nvml_vram']['peak_mib']}MiB/{NVML_VRAM_LIMIT_MIB}MiB max_drift={max_drift:.4f})"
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
