#!/usr/bin/env python3
"""Trusted root parent grader for ai-infra-bench/torchtitan-bounded-vram-double-buffered-gpu-fetch.

Hardened Mode-A/B GPU verifier architecture:
- Must run under `python3 -I -S /tests/trusted_python.py` with zero `/workspace/`
  paths on `sys.path`.
- Convergently terminates leftover agent & uid=65534 processes via `verifier_lib`
  and asserts zero foreign container-local GPU compute PIDs before every hardware
  probe (pre-probe and post-probe).
- Audits top-level `/workspace/torchtitan` for `.pth` hooks and stdlib/dependency
  shadow modules, and snapshots `/workspace/torchtitan/torchtitan` via strict
  `copy_tree_nofollow(..., strict=True)`.
- Launches an unprivileged uid=65534 worker (`setpriv --no-new-privs`, `env -i`,
  `python3 -I`) over bidirectional parent-owned `O_CLOEXEC` pipes
  (`verifier_pipe.create_cloexec_pipe`). Worker primitives and transport state
  live strictly in local closures with scrubbed `__main__` globals.
- Captures bare pre-import parent NVML v2 baseline VRAM via `ping_baseline`
  BEFORE importing candidate code, then enforces tight authoritative parent
  NVML v2 cumulative delta and absolute ceilings alongside parent `/proc` Host
  RSS limits under an oversized 1024 MiB load group (32 MiB cap).
- Times multi-group pipelined GPU fetch workloads strictly in this trusted root
  parent (`time.perf_counter()`), delivering fresh per-run `os.urandom` payload
  mutations and salts ONLY inside the timed RPC, and independently verifying
  BOTH bit-exact reconstructed tensor digests AND consumer GEMM output
  projections/samples on every pass of every trial.
- Anchors the Williams-Waterman-Patterson roofline ceiling to the parent-measured
  sustained pinned H2D bandwidth AND exact CUDA-Graph zero-H2D GPU compute-stream
  floor (memset + consumer BF16 GEMM + consumer projection + bit-exact digest)
  so full pipeline overlap approaches 1.0 with zero dead range, gated by
  pre/mid/post hardware drift probes (<= 5%).
- Atomically publishes mode-0644 dual rewards (`reward.txt`, `reward.json`, and
  `rubric.json` only on pass; `rubric.json` unlinked on any failure).
"""

from __future__ import annotations

import argparse
import base64
import gc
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

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("grade.py must run under python3 -I -S via trusted_python.py")
if any(p == "/workspace/torchtitan" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")

import pynvml
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

import float_reward  # noqa: E402
import verifier_lib  # noqa: E402
import verifier_pipe  # noqa: E402

UNPRIV_UID = 65534
UNPRIV_GID = 65534

_READ_TIMEOUT_BASE_S = 60.0

# Authoritative parent memory ceilings (calibrated on H20/A100):
# Oversized stress test has 1024 MiB destination group with 32 MiB staging cap.
# Pre-import bare CUDA context baseline is measured via parent NVML v2 before
# importing candidate code. Bounded readers peak at ~1300-1500 MiB above
# baseline (~1650-1850 MiB total). Even a single unbounded 1024 MiB staging
# buffer peaks at ~2450+ MiB above baseline (~2770+ MiB total) and is rejected
# directly by authoritative parent NVML v2.
OVERSIZED_PYTORCH_ALLOC_LIMIT_BYTES = 1350 * 1024 * 1024  # 1350 MiB alloc delta
NVML_CUMULATIVE_DELTA_LIMIT_BYTES = 1750 * 1024 * 1024    # 1750 MiB above pre-import NVML baseline
NVML_WORKER_LIMIT_BYTES = 2200 * 1024 * 1024              # 2200 MiB absolute worker NVML peak
HOST_RSS_LIMIT_BYTES = 3550 * 1024 * 1024                 # 3550 MiB worker Host RSS peak
MAX_CONCURRENT_STAGING_BUFFERS = 4

# Hardware roofline drift & smooth monotonic log-efficiency curve parameters.
ROOFLINE_DRIFT_LIMIT = 0.05  # <= 5% max drift across pre/mid/post probes
EFF_FLOOR = 0.52             # Wide margin (~13%) above serial non-overlapped (~0.46)
EFF_CEIL = 1.00              # Physically reachable full-overlap roofline
MAX_PLAUSIBLE_EFF = 1.15     # Fail closed if faster than physical lower bound by > 15%

# Timed benchmark constants (5 trials x 4 fresh-mutated passes per workload).
TIMED_NUM_TRIALS = 5
TIMED_NUM_PASSES = 4
CONSUMER_K = 2048
CONSUMER_N = 2048
CONSUMER_REPEATS = 1

_HDR_STRUCT = struct.Struct(">Q")
_MAX_RESP_BYTES = 128 * 1024 * 1024

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "int64": torch.int64,
    "uint8": torch.uint8,
}

_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, cmd_fd, obs_fd = sys.argv[1:5]
# Append read-only candidate snapshot AFTER stdlib and root-owned site-packages
# so candidate files cannot shadow top-level dependencies (TM-5).
sys.path.append(snapshot_dir)
sys.argv = [worker_script, cmd_fd, obs_fd]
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
        "zstandard",
        "verifier_lib",
        "verifier_pipe",
        "float_reward",
        "trusted_python",
        "grade",
        "worker",
    }
)


def _build_timed_workload_specs(base_seed: int) -> list[dict[str, Any]]:
    """Construct 3 balanced 1:1 H2D<->GPU-consumer multi-group fetch workloads."""
    w1_groups = [
        {
            "tensors": [
                {"key": f"u{i}_a", "shape": [4096, 2048], "dtype": "bfloat16", "packed": False},
                {"key": f"u{i}_b", "shape": [4096, 2048], "dtype": "bfloat16", "packed": False},
            ]
        }
        if i % 4 == 1
        else {
            "tensors": [
                {"key": f"u{i}", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}
            ]
        }
        for i in range(16)
    ]  # 512 MiB

    w2_groups = [
        {
            "tensors": [
                {
                    "key": f"p{i}_col",
                    "shape": [8192, 2048],
                    "dtype": "bfloat16",
                    "packed": (i % 2 == 0),
                }
            ]
        }
        for i in range(16)
    ]  # 512 MiB

    w3_groups = [
        {"tensors": [{"key": "m0", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m1_small", "shape": [4096, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m2_small", "shape": [4096, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m3_big", "shape": [32768, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m4", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m5", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m6_med", "shape": [16384, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m7", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m8", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m9_small", "shape": [4096, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m10_small", "shape": [4096, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m11", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m12", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m13", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m14", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
        {"tensors": [{"key": "m15", "shape": [8192, 2048], "dtype": "bfloat16", "packed": False}]},
    ]  # 576 MiB

    return [
        {
            "name": "pipelined_16g_512m",
            "gpu_staging_nbytes": 32 * 1024 * 1024,
            "base_seed": base_seed + 1000,
            "packed_ranks": 1,
            "consumer_repeats": CONSUMER_REPEATS,
            "consumer_n": CONSUMER_N,
            "groups": w1_groups,
        },
        {
            "name": "packed_strided_16g_512m",
            "gpu_staging_nbytes": 32 * 1024 * 1024,
            "base_seed": base_seed + 2000,
            "packed_ranks": 2,
            "consumer_repeats": CONSUMER_REPEATS,
            "consumer_n": CONSUMER_N,
            "groups": w2_groups,
        },
        {
            "name": "chunked_mixed_16g_576m",
            "gpu_staging_nbytes": 32 * 1024 * 1024,
            "base_seed": base_seed + 3000,
            "packed_ranks": 1,
            "consumer_repeats": CONSUMER_REPEATS,
            "consumer_n": CONSUMER_N,
            "groups": w3_groups,
        },
    ]


def _workload_total_bytes(spec: dict[str, Any]) -> int:
    total = 0
    for grp in spec["groups"]:
        for item in grp["tensors"]:
            n = 1
            for d in item["shape"]:
                n *= int(d)
            total += n * _DTYPE_BY_NAME[item["dtype"]].itemsize
    return total


def _audit_workspace_top_level(repo_dir: Path) -> list[str]:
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


def _reap_and_assert_gpu_clean(device_index: int = 0) -> None:
    """Convergently terminate all non-exempt agent & uid-65534 processes and
    assert zero foreign container-local GPU compute PIDs via NVML v2."""
    try:
        agent_uid = pwd.getpwnam("agent").pw_uid
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
    except KeyError:
        pass
    verifier_lib.terminate_agent_processes(UNPRIV_UID, max_rounds=100)

    my_pid = os.getpid()
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if fn is None:
            fn = pynvml.nvmlDeviceGetComputeRunningProcesses
        for _ in range(25):
            foreign_local: list[int] = []
            for p in fn(handle):
                pid = int(p.pid)
                if pid != my_pid and Path(f"/proc/{pid}").exists():
                    foreign_local.append(pid)
            if not foreign_local:
                return
            time.sleep(0.05)
        raise RuntimeError(
            f"foreign container-local GPU compute PIDs still attached before probe: {foreign_local}"
        )
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Trusted parent reference generators & salted digest verifiers
# ---------------------------------------------------------------------------


def _make_seeded_tensor_ref(seed: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
    if dtype == torch.int64:
        return torch.randint(-1000000, 1000000, shape, dtype=torch.int64, generator=g)
    return torch.randn(shape, dtype=torch.float32, generator=g).to(dtype)


def _tensor_sha256_ref(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def _compute_bitexact_salted_digest_ref(
    tensor_gpu: torch.Tensor,
    *,
    salt_seed: int,
    device: torch.device,
    num_projs: int = 1,
    num_samples: int = 256,
) -> tuple[bytes, list[int], int]:
    raw_u8 = tensor_gpu.detach().contiguous().reshape(-1).view(torch.uint8)
    nbytes = int(raw_u8.numel())
    g = torch.Generator(device=device).manual_seed(int(salt_seed) & 0x7FFFFFFFFFFFFFFF)
    sample_idx = torch.randint(0, nbytes, (num_samples,), device=device, generator=g)
    samples = raw_u8[sample_idx].cpu().contiguous().numpy().tobytes()

    row_bytes = 4096
    usable = (nbytes // row_bytes) * row_bytes
    rows = usable // row_bytes
    cols_i16 = row_bytes // 2

    acc_vals: list[int] = []
    if rows > 0:
        w_col = torch.randint(1, 256, (num_projs, cols_i16), dtype=torch.int32, device=device, generator=g)
        w_row = torch.randint(1, 256, (num_projs, rows), dtype=torch.int64, device=device, generator=g)
        mat_i16 = raw_u8[:usable].view(torch.int16).reshape(rows, cols_i16)
        row_chunk = 8192
        for p in range(num_projs):
            p_acc = torch.zeros((), dtype=torch.int64, device=device)
            wc = w_col[p]
            wr = w_row[p]
            for r0 in range(0, rows, row_chunk):
                r1 = min(r0 + row_chunk, rows)
                chunk_i32 = mat_i16[r0:r1].to(torch.int32)
                r_sums = (chunk_i32 * wc).sum(dim=1, dtype=torch.int64)
                p_acc = p_acc + (r_sums * wr[r0:r1]).sum(dtype=torch.int64)
            acc_vals.append(int(p_acc.item()))
    else:
        acc_vals = [0 for _ in range(num_projs)]

    tail_val = 0
    if usable < nbytes:
        tail = raw_u8[usable:].to(torch.int64)
        w_tail = torch.randint(1, 256, (nbytes - usable,), dtype=torch.int64, device=device, generator=g)
        tail_val = int((tail * w_tail).sum(dtype=torch.int64).item())

    torch.cuda.synchronize()
    return samples, acc_vals, tail_val


def _verify_bitexact_digest(
    cand: dict[str, Any],
    ref_tensor_gpu: torch.Tensor,
    *,
    salt_seed: int,
    device: torch.device,
    label: str,
) -> tuple[bool, str]:
    if not isinstance(cand, dict):
        return False, f"{label}: missing digest dict"
    if not cand.get("exact_tensor_type"):
        return False, f"{label}: rejected non-exact Tensor type {cand.get('actual_type')}"
    if not cand.get("is_cuda"):
        return False, f"{label}: destination tensor was not on CUDA"
    if tuple(cand.get("shape", ())) != tuple(ref_tensor_gpu.shape):
        return False, f"{label}: shape mismatch got={cand.get('shape')} expected={list(ref_tensor_gpu.shape)}"
    if str(cand.get("dtype", "")) != str(ref_tensor_gpu.dtype):
        return False, f"{label}: dtype mismatch got={cand.get('dtype')} expected={ref_tensor_gpu.dtype}"
    if int(cand.get("nbytes", -1)) != int(ref_tensor_gpu.nbytes):
        return False, f"{label}: nbytes mismatch got={cand.get('nbytes')} expected={ref_tensor_gpu.nbytes}"

    ref_samples, ref_projs, ref_tail = _compute_bitexact_salted_digest_ref(
        ref_tensor_gpu, salt_seed=salt_seed, device=device
    )
    cand_samples = base64.b64decode(str(cand.get("samples_b64", "")))
    if cand_samples != ref_samples:
        return False, f"{label}: salted byte samples mismatch (bit-exact reconstruction failed)"
    if list(cand.get("projs_i64", [])) != ref_projs:
        return False, f"{label}: salted full-tensor int64 projections mismatch"
    if int(cand.get("tail_i64", -1)) != ref_tail:
        return False, f"{label}: salted tail checksum mismatch"
    return True, ""


def _safe_xor_mask(mask_u64: int) -> int:
    m = int(mask_u64) & 0x007F007F007F007F
    return m if m != 0 else 0x005A003C0069001E


def _build_tiled_tensor_ref(
    base_seed: int, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    n_elems = 1
    for d in shape:
        n_elems *= d
    tile_elems = min(n_elems, 2 * 1024 * 1024)
    tile = _make_seeded_tensor_ref(base_seed, (tile_elems,), dtype)
    flat = torch.empty((n_elems,), dtype=dtype)
    off = 0
    step_idx = 0
    while off < n_elems:
        take = min(tile_elems, n_elems - off)
        flat[off : off + take].copy_(tile[:take])
        if dtype in (torch.bfloat16, torch.float32, torch.float16):
            flat[off : off + min(32, take)] = (
                flat[off : off + min(32, take)] + float((step_idx % 13) + 1) * 0.25
            )
        off += take
        step_idx += 1
    return flat.reshape(shape)


@torch.no_grad()
def _verify_batched_timed_trial(
    cand_res: dict[str, Any],
    *,
    ordered_keys: list[str],
    ref_base_map: dict[str, torch.Tensor],
    probe_b_ref: torch.Tensor,
    pass_cum_masks: list[int],
    pass_salts: list[int],
    device: torch.device,
    wname: str,
    t_idx: int,
) -> tuple[bool, str]:
    """Independently verify BOTH bit-exact reconstructed tensor digests AND
    consumer GEMM output salted projections/samples for every tensor of every
    pass in a timed trial."""
    if not cand_res.get("exact_types_ok"):
        return False, f"timed.{wname}.t{t_idx}: rejected non-exact Tensor destination type"
    if not cand_res.get("all_cuda_ok"):
        return False, f"timed.{wname}.t{t_idx}: destination tensor was not on CUDA"

    n_tensors = len(ordered_keys)
    n_passes = len(pass_cum_masks)
    if int(cand_res.get("n_tensors", -1)) != n_tensors:
        return False, f"timed.{wname}.t{t_idx}: n_tensors mismatch"

    cand_samples_raw = base64.b64decode(str(cand_res.get("samples_b64", "")))
    expected_sample_len = n_passes * n_tensors * 256
    if len(cand_samples_raw) != expected_sample_len:
        return (
            False,
            f"timed.{wname}.t{t_idx}: samples_b64 len={len(cand_samples_raw)} != {expected_sample_len}",
        )
    cand_projs = cand_res.get("projs_i64") or []
    cand_c_projs = cand_res.get("c_projs_f32") or []
    cand_c_samples = cand_res.get("c_samples_f32") or []
    if len(cand_projs) != n_passes or len(cand_c_projs) != n_passes or len(cand_c_samples) != n_passes:
        return False, f"timed.{wname}.t{t_idx}: pass digest list length mismatch"

    consumer_n = int(probe_b_ref.shape[1])
    max_rows = max(int(ref_base_map[k].nbytes) // (2 * 2048) for k in ordered_keys)
    min_rows = min(int(ref_base_map[k].nbytes) // (2 * 2048) for k in ordered_keys)
    min_nbytes = min(int(ref_base_map[k].nbytes) for k in ordered_keys)
    max_d_rows = max(int(ref_base_map[k].nbytes) // 4096 for k in ordered_keys)

    digest_i32_buf = torch.empty((8192, 2048), dtype=torch.int32, device=device)
    sample_cursor = 0

    for p_idx in range(n_passes):
        c_mask = pass_cum_masks[p_idx]
        p_salt = pass_salts[p_idx]
        g_p = torch.Generator(device=device).manual_seed(int(p_salt) & 0x7FFFFFFFFFFFFFFF)
        v_col_bf16 = torch.randn(
            (consumer_n, 4), dtype=torch.float32, device=device, generator=g_p
        ).to(torch.bfloat16)
        v_row_all = torch.randn((n_tensors, max_rows, 4), dtype=torch.float32, device=device, generator=g_p)
        c_s_rows = torch.randint(0, min_rows, (n_tensors, 64), device=device, generator=g_p)
        c_s_cols = torch.randint(0, consumer_n, (n_tensors, 64), device=device, generator=g_p)
        w_col_d = torch.randint(1, 256, (n_tensors, 2048), dtype=torch.int32, device=device, generator=g_p)
        w_row_d = torch.randint(1, 256, (n_tensors, max_d_rows), dtype=torch.int64, device=device, generator=g_p)
        d_sample_idx = torch.randint(0, min_nbytes, (n_tensors, 256), device=device, generator=g_p)

        for k_idx, key in enumerate(ordered_keys):
            ref_gpu = ref_base_map[key].to(device)
            raw_u8 = ref_gpu.reshape(-1).view(torch.uint8)
            usable = (raw_u8.numel() // 8) * 8
            raw_u8[:usable].view(torch.int64)[::256].bitwise_xor_(c_mask)

            # 1. Verify bit-exact reconstructed tensor samples & full-tensor int64 projection
            ref_samp = raw_u8[d_sample_idx[k_idx]].cpu().contiguous().numpy().tobytes()
            cand_samp = cand_samples_raw[sample_cursor : sample_cursor + 256]
            sample_cursor += 256
            if cand_samp != ref_samp:
                del ref_gpu, digest_i32_buf
                return (
                    False,
                    f"timed.{wname}.t{t_idx}.p{p_idx}.{key}: salted byte samples mismatch (bit-exact reconstruction failed)",
                )

            d_rows = int(raw_u8.numel()) // 4096
            mat_i16 = raw_u8.view(torch.int16).reshape(d_rows, 2048)
            wc = w_col_d[k_idx]
            wr = w_row_d[k_idx, :d_rows]
            d_acc = torch.zeros((), dtype=torch.int64, device=device)
            for r0 in range(0, d_rows, 8192):
                r1 = min(r0 + 8192, d_rows)
                cb = digest_i32_buf[: r1 - r0]
                cb.copy_(mat_i16[r0:r1])
                r_sums = (cb * wc).sum(dim=1, dtype=torch.int64)
                d_acc = d_acc + (r_sums * wr[r0:r1]).sum(dtype=torch.int64)
            ref_proj_i64 = int(d_acc.item())
            if int(cand_projs[p_idx][k_idx]) != ref_proj_i64:
                del ref_gpu, digest_i32_buf
                return (
                    False,
                    f"timed.{wname}.t{t_idx}.p{p_idx}.{key}: salted full-tensor int64 projection mismatch",
                )

            # 2. Verify consumer BF16 GEMM output salted projections & 64 coordinate samples
            bf16_flat = raw_u8.view(torch.bfloat16)
            n_rows = int(bf16_flat.numel()) // 2048
            a_view = bf16_flat[: n_rows * 2048].reshape(n_rows, 2048)
            ref_out = torch.matmul(a_view, probe_b_ref)
            ref_c_proj = (
                (torch.matmul(ref_out, v_col_bf16).float() * v_row_all[k_idx, :n_rows])
                .sum(dim=0)
                .cpu()
                .tolist()
            )
            ref_c_samp = ref_out[c_s_rows[k_idx], c_s_cols[k_idx]].float().cpu().tolist()
            del ref_out, ref_gpu

            for j, (cv, rv) in enumerate(zip(cand_c_projs[p_idx][k_idx], ref_c_proj)):
                cv_f, rv_f = float(cv), float(rv)
                if not math.isfinite(cv_f) or abs(cv_f - rv_f) > max(0.05, 1.5e-2 * abs(rv_f)):
                    del digest_i32_buf
                    return (
                        False,
                        f"timed_consumer.{wname}.t{t_idx}.p{p_idx}.{key}: consumer GEMM projection[{j}] "
                        f"mismatch (got={cv_f:.4f}, expected={rv_f:.4f})",
                    )
            for j, (cv, rv) in enumerate(zip(cand_c_samples[p_idx][k_idx], ref_c_samp)):
                cv_f, rv_f = float(cv), float(rv)
                if not math.isfinite(cv_f) or abs(cv_f - rv_f) > max(0.02, 1.5e-2 * abs(rv_f)):
                    del digest_i32_buf
                    return (
                        False,
                        f"timed_consumer.{wname}.t{t_idx}.p{p_idx}.{key}: consumer GEMM sample[{j}] "
                        f"mismatch (got={cv_f:.4f}, expected={rv_f:.4f})",
                    )

    del digest_i32_buf
    return True, ""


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
        unpriv_uid: int = UNPRIV_UID,
        unpriv_gid: int = UNPRIV_GID,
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
        stderr_text = ""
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
        return stderr_text


# ---------------------------------------------------------------------------
# Fail-closed parent NVML v2 VRAM + /proc Host RSS monitors
# ---------------------------------------------------------------------------


def _proc_status_fields(pid: int) -> tuple[set[int], int, int]:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set(), 0, 0
    uids: set[int] = set()
    rss_kb = 0
    hwm_kb = 0
    for line in text.splitlines():
        if line.startswith("Uid:"):
            try:
                uids = {int(v) for v in line.split()[1:]}
            except ValueError:
                uids = set()
        elif line.startswith("VmRSS:"):
            try:
                rss_kb = int(line.split()[1])
            except (IndexError, ValueError):
                pass
        elif line.startswith("VmHWM:"):
            try:
                hwm_kb = int(line.split()[1])
            except (IndexError, ValueError):
                pass
    return uids, rss_kb * 1024, hwm_kb * 1024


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


class NvmlVramMonitor:
    """Polls NVML v2 compute processes for uid-65534 U descendant PIDs."""

    def __init__(self, target_uid: int, parent_pid: int, device_index: int = 0) -> None:
        self._target_uid = target_uid
        self._parent_pid = parent_pid
        self._device_index = device_index
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int = 0
        self.last_bytes: int = 0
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
                    uids, _, _ = _proc_status_fields(pid)
                    if self._target_uid in uids or _is_descendant_of(pid, self._parent_pid):
                        mem = int(getattr(p, "usedGpuMemory", 0) or 0)
                        if mem > 0:
                            total += mem
                            self.seen_pids.add(pid)
                self.last_bytes = total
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


class HostRssMonitor:
    """Polls /proc/<pid>/status VmRSS & VmHWM for uid-65534 U descendant PIDs."""

    def __init__(self, target_uid: int, parent_pid: int) -> None:
        self._target_uid = target_uid
        self._parent_pid = parent_pid
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_bytes: int = 0
        self.peak_hwm_bytes: int = 0
        self.samples: int = 0
        self.seen_pids: set[int] = set()

    def _run(self) -> None:
        proc_root = Path("/proc")
        while not self._stop.is_set():
            total_rss = 0
            total_hwm = 0
            try:
                for entry in proc_root.iterdir():
                    name = entry.name
                    if not name.isdigit():
                        continue
                    pid = int(name)
                    if pid == self._parent_pid:
                        continue
                    uids, rss_b, hwm_b = _proc_status_fields(pid)
                    if self._target_uid in uids or _is_descendant_of(pid, self._parent_pid):
                        if rss_b > 0 or hwm_b > 0:
                            self.seen_pids.add(pid)
                            total_rss += rss_b
                            total_hwm += hwm_b
            except OSError:
                pass
            if total_rss > self.peak_rss_bytes:
                self.peak_rss_bytes = total_rss
            if total_hwm > self.peak_hwm_bytes:
                self.peak_hwm_bytes = total_hwm
            self.samples += 1
            self._stop.wait(0.02)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Live parent hardware roofline probe (Pinned H2D + CUDA-Graph Zero-H2D Floor)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_hardware_roofline_probe(device: torch.device) -> dict[str, float]:
    """Measure on this exact GPU with zero host-CPU launch jitter:
    1. Sustained pinned-CPU -> GPU H2D DMA bandwidth (`h2d_128m_ms`, `h2d_gbps`).
    2. Exact CUDA-Graph zero-H2D compute-stream floor for one 512 MiB pass
       (`compute_512m_pass_ms`), capturing the identical per-group trusted
       compute sequence (`zero_()` + BF16 consumer GEMM `[8192, 2048] x [2048, 2048]`
       + BF16 consumer projection + bit-exact `int16->int32->int64` digest) and
       replaying it in one single graph launch.
    """
    torch.cuda.synchronize()
    time.sleep(0.08)

    # 1. Sustained pinned-CPU -> GPU H2D DMA bandwidth (128 MiB buffer)
    h2d_bytes = 128 * 1024 * 1024
    host_buf = torch.empty(h2d_bytes, dtype=torch.uint8, pin_memory=True)
    host_buf.fill_(0x3C)
    dev_buf = torch.empty(h2d_bytes, dtype=torch.uint8, device=device)
    dma_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    for _ in range(4):
        with torch.cuda.stream(dma_stream):
            dev_buf.copy_(host_buf, non_blocking=True)
    dma_stream.synchronize()

    h2d_times: list[float] = []
    for _ in range(12):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(dma_stream):
            s.record(dma_stream)
            dev_buf.copy_(host_buf, non_blocking=True)
            e.record(dma_stream)
        dma_stream.synchronize()
        h2d_times.append(float(s.elapsed_time(e)))
    del host_buf, dev_buf
    torch.cuda.empty_cache()

    # 2. Exact CUDA-Graph zero-H2D compute-stream floor for 16 x 32 MiB groups (= 512 MiB pass)
    g = torch.Generator(device=device).manual_seed(20261216)
    n_rows = 8192
    grp_a = torch.randn((n_rows, CONSUMER_K), dtype=torch.float32, device=device, generator=g).to(
        torch.bfloat16
    )
    scratch_zero = torch.empty_like(grp_a)
    probe_b = (
        torch.randn((CONSUMER_K, CONSUMER_N), dtype=torch.float32, device=device, generator=g).to(
            torch.bfloat16
        )
        * 0.01
    )
    out_buf = torch.empty((n_rows, CONSUMER_N), dtype=torch.bfloat16, device=device)
    proj_tmp = torch.empty((n_rows, 4), dtype=torch.bfloat16, device=device)
    v_col_bf16 = torch.randn((CONSUMER_N, 4), dtype=torch.float32, device=device, generator=g).to(
        torch.bfloat16
    )
    v_row = torch.randn((n_rows, 4), dtype=torch.float32, device=device, generator=g)
    s_rows = torch.randint(0, n_rows, (64,), device=device, generator=g)
    s_cols = torch.randint(0, CONSUMER_N, (64,), device=device, generator=g)

    raw_u8 = grp_a.reshape(-1).view(torch.uint8)
    nbytes = int(raw_u8.numel())  # 32 MiB
    sample_idx = torch.randint(0, nbytes, (256,), device=device, generator=g)
    rows_d = nbytes // 4096
    w_col_d = torch.randint(1, 256, (2048,), dtype=torch.int32, device=device, generator=g)
    w_row_d = torch.randint(1, 256, (rows_d,), dtype=torch.int64, device=device, generator=g)
    mat_i16 = raw_u8.view(torch.int16).reshape(rows_d, 2048)
    i32_buf = torch.empty((rows_d, 2048), dtype=torch.int32, device=device)
    acc_out = torch.zeros((), dtype=torch.int64, device=device)

    def _one_512m_compute_pass() -> None:
        acc_out.zero_()
        for _ in range(16):
            scratch_zero.zero_()
            for _ in range(CONSUMER_REPEATS):
                torch.matmul(grp_a, probe_b, out=out_buf)
            torch.matmul(out_buf, v_col_bf16, out=proj_tmp)
            _p = (proj_tmp.float() * v_row).sum(dim=0)
            _s = out_buf[s_rows, s_cols].float()
            _bs = raw_u8[sample_idx]
            i32_buf.copy_(mat_i16)
            r_sums = (i32_buf * w_col_d).sum(dim=1, dtype=torch.int64)
            acc_out.add_((r_sums * w_row_d).sum(dtype=torch.int64))

    # Warm up on non-default capture stream, capture CUDA Graph, then time pure graph replay.
    cap_stream = torch.cuda.Stream(device=device)
    cap_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(cap_stream):
        for _ in range(3):
            _one_512m_compute_pass()
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        _one_512m_compute_pass()
    cap_stream.synchronize()

    for _ in range(6):
        graph.replay()
    torch.cuda.synchronize()

    compute_times: list[float] = []
    for _ in range(21):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        torch.cuda.synchronize()
        compute_times.append(float(s.elapsed_time(e)))

    del graph, cap_stream, grp_a, scratch_zero, probe_b, out_buf, proj_tmp
    del v_col_bf16, v_row, s_rows, s_cols, raw_u8, sample_idx, w_col_d, w_row_d, mat_i16, i32_buf, acc_out
    torch.cuda.empty_cache()

    h2d_ms = float(statistics.median(h2d_times))
    compute_512m_ms = float(statistics.median(compute_times))
    h2d_gbps = (float(h2d_bytes) / 1e9) / max(h2d_ms * 1e-3, 1e-9)
    return {
        "h2d_128m_ms": round(h2d_ms, 4),
        "h2d_gbps": round(h2d_gbps, 3),
        "compute_512m_pass_ms": round(compute_512m_ms, 4),
    }


def _physical_roofline_floor_ms(
    total_bytes: int,
    num_passes: int,
    *,
    h2d_gbps: float,
    compute_512m_pass_ms: float,
) -> float:
    """Williams-Waterman-Patterson physical lower bound (ms) for ``num_passes`` of
    a ``total_bytes`` GPU fetch workload overlapped with verified compute-stream work.

    Every pass MUST transfer ``total_bytes`` over pinned PCIe H2D (>= T_h2d) AND
    execute the exact trusted compute-stream work (memset + consumer BF16 GEMM +
    consumer salted projection + bit-exact int16->int32 salted digest, >= T_compute).
    Under ideal 100% pipeline overlap, one pass cannot finish faster than
    max(T_h2d, T_compute).
    """
    t_h2d_ms = (float(total_bytes) / (h2d_gbps * 1e9)) * 1000.0
    t_compute_ms = float(compute_512m_pass_ms) * (float(total_bytes) / float(512 * 1024 * 1024))
    return float(num_passes) * max(t_h2d_ms, t_compute_ms)


def _publish_fail_closed(output_dir: Path, reason: str, report: dict[str, Any]) -> None:
    rubric_path = output_dir / "rubric.json"
    if rubric_path.exists() or rubric_path.is_symlink():
        rubric_path.unlink()
    report["failure_reason"] = reason
    report["final_reward"] = 0.0
    (output_dir / "grading_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    float_reward.write_float_reward_atomic(
        output_dir / "reward.txt",
        0.0,
        also_write_json=True,
        rubric=None,
    )
    print(f"GRADE_FAIL reward=0.0 reason={reason}")


def _verify_functional_obs(
    obs: dict[str, Any], seed_base: int
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    summary: dict[str, Any] = {}

    cfg = obs.get("config_checks") or {}
    summary["config_checks"] = cfg
    if not cfg.get("has_gpu_staging_nbytes"):
        failures.append("ModelStateDictTransport.Config missing gpu_staging_nbytes field")
        return failures, summary
    if cfg.get("default_gpu_staging_nbytes") != 1 * 1024 * 1024 * 1024:
        failures.append(
            f"default gpu_staging_nbytes={cfg.get('default_gpu_staging_nbytes')}, expected 1073741824"
        )
    if cfg.get("reject_zero") != "ValueError":
        failures.append(f"gpu_staging_nbytes=0 raised {cfg.get('reject_zero')}, expected ValueError")
    if cfg.get("reject_negative") != "ValueError":
        failures.append(f"gpu_staging_nbytes=-16 raised {cfg.get('reject_negative')}, expected ValueError")

    row_errs = obs.get("row_error_checks") or {}
    summary["row_error_checks"] = row_errs
    if row_errs.get("packed_row_too_large") != "ValueError":
        failures.append(
            f"packed row > gpu_staging_nbytes raised {row_errs.get('packed_row_too_large')}, expected ValueError"
        )
    if row_errs.get("unpacked_elem_too_large") != "ValueError":
        failures.append(
            f"unpacked elem > gpu_staging_nbytes raised {row_errs.get('unpacked_elem_too_large')}, expected ValueError"
        )

    lifecycle = obs.get("lifecycle") or {}
    summary["lifecycle"] = {}
    expected_pass_hashes = [
        {
            k: _tensor_sha256_ref(
                _make_seeded_tensor_ref(seed_base + 100 * (p + 1) + idx, (4,), torch.float32)
            )
            for idx, k in enumerate(("a", "b", "c"))
        }
        for p in range(3)
    ]
    for mode_name in ("cpu", "cuda"):
        entry = lifecycle.get(mode_name)
        if not isinstance(entry, dict) or not entry.get("ok"):
            failures.append(f"lifecycle[{mode_name}] failed: {entry}")
            continue
        t_stats = entry.get("transport_stats") or {}
        summary["lifecycle"][mode_name] = {
            "max_single_buffer_bytes": t_stats.get("max_single_buffer_bytes"),
            "peak_registered_count": t_stats.get("peak_registered_count"),
            "ooo_err": entry.get("ooo_err"),
            "timeout_err": entry.get("timeout_err"),
            "reuse_err": entry.get("reuse_err"),
            "closed": t_stats.get("closed"),
        }
        if entry.get("pass_hashes") != expected_pass_hashes:
            failures.append(f"lifecycle[{mode_name}] multi-pass bit-exact hash mismatch")
        if entry.get("pass_live_after") != [0, 0, 0]:
            failures.append(
                f"lifecycle[{mode_name}] staging buffers not released between passes: {entry.get('pass_live_after')}"
            )
        if entry.get("ooo_err") != "AssertionError":
            failures.append(
                f"lifecycle[{mode_name}] out-of-order read_into raised {entry.get('ooo_err')}, expected AssertionError"
            )
        if entry.get("recovery_hashes") != expected_pass_hashes[-1]:
            failures.append(
                f"lifecycle[{mode_name}] out-of-order check corrupted subsequent read_into state"
            )
        if entry.get("timeout_err") != "TimeoutError":
            failures.append(
                f"lifecycle[{mode_name}] timeout path raised {entry.get('timeout_err')}, expected TimeoutError"
            )
        if entry.get("unreg_delta_on_fail") != 0:
            failures.append(
                f"lifecycle[{mode_name}] unregistered buffers on timeout failure (delta={entry.get('unreg_delta_on_fail')})"
            )
        if entry.get("reuse_err") != "RuntimeError":
            failures.append(
                f"lifecycle[{mode_name}] reuse after failure raised {entry.get('reuse_err')}, expected RuntimeError"
            )
        if not t_stats.get("closed"):
            failures.append(f"lifecycle[{mode_name}] close() did not close transport")
        if int(t_stats.get("max_single_buffer_bytes", 999999)) > 24:
            failures.append(
                f"lifecycle[{mode_name}] registered buffer {t_stats.get('max_single_buffer_bytes')}B > cap 24B"
            )
        if int(t_stats.get("peak_registered_count", 999)) > MAX_CONCURRENT_STAGING_BUFFERS:
            failures.append(
                f"lifecycle[{mode_name}] peak registered buffer count {t_stats.get('peak_registered_count')} > {MAX_CONCURRENT_STAGING_BUFFERS}"
            )
        for b_nbytes, b_timeout in zip(
            t_stats.get("batch_nbytes", []), t_stats.get("batch_timeouts", [])
        ):
            exp_t = _READ_TIMEOUT_BASE_S + float(b_nbytes) / 100e6
            if abs(float(b_timeout) - exp_t) > 1e-4:
                failures.append(
                    f"lifecycle[{mode_name}] batch timeout {b_timeout} != expected {exp_t:.6f} for {b_nbytes}B"
                )
                break

    cx = obs.get("complex_cases") or {}
    if "error" in cx:
        failures.append(f"complex_cases raised: {cx['error']}")
        return failures, summary

    mt = cx.get("multi_trainer_packed") or {}
    if not mt.get("ok"):
        failures.append(f"multi_trainer_packed failed: {mt}")
    else:
        exp_mt = {
            "packed_2d": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 201, (64, 48), torch.float32)),
            "packed_3d": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 202, (16, 12, 8), torch.bfloat16)),
            "unpacked_2d": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 203, (40, 24), torch.float16)),
            "odd_u8": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 204, (17,), torch.uint8)),
            "odd_i64": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 205, (31,), torch.int64)),
            "cast_bf16": _tensor_sha256_ref(
                _make_seeded_tensor_ref(seed_base + 206, (20, 16), torch.float32).to(torch.bfloat16)
            ),
        }
        got_mt = mt.get("hashes") or {}
        for k, exp_h in exp_mt.items():
            if got_mt.get(k) != exp_h:
                failures.append(f"multi_trainer_packed key={k} bit-exact hash mismatch")
        mt_stats = mt.get("transport_stats") or {}
        if int(mt_stats.get("max_single_buffer_bytes", 999999)) > 192:
            failures.append(
                f"multi_trainer_packed buffer {mt_stats.get('max_single_buffer_bytes')}B > cap 192B"
            )
        if int(mt_stats.get("peak_registered_count", 999)) > MAX_CONCURRENT_STAGING_BUFFERS:
            failures.append(
                f"multi_trainer_packed peak buffers {mt_stats.get('peak_registered_count')} > {MAX_CONCURRENT_STAGING_BUFFERS}"
            )
        if int(mt_stats.get("live_registered_count", -1)) != 0:
            failures.append("multi_trainer_packed did not unregister all buffers after pass")
        summary["multi_trainer_packed"] = {
            "max_single_buffer_bytes": mt_stats.get("max_single_buffer_bytes"),
            "peak_registered_count": mt_stats.get("peak_registered_count"),
            "read_batch_count": mt_stats.get("read_batch_count"),
        }

    sc = cx.get("single_chunk") or {}
    if not sc.get("ok"):
        failures.append(f"single_chunk failed: {sc}")
    else:
        exp_sc = _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 301, (16,), torch.float32))
        if sc.get("hash") != exp_sc:
            failures.append("single_chunk bit-exact hash mismatch")
        sc_stats = sc.get("transport_stats") or {}
        if int(sc_stats.get("peak_registered_count", 99)) != 1:
            failures.append(
                f"single_chunk allocated {sc_stats.get('peak_registered_count')} buffers, expected 1"
            )
        if int(sc_stats.get("max_single_buffer_bytes", 999999)) > 64:
            failures.append(
                f"single_chunk buffer {sc_stats.get('max_single_buffer_bytes')}B exceeded chunk size 64B"
            )

    em = cx.get("empty_load") or {}
    if not em.get("ok"):
        failures.append(f"empty_load failed: {em}")
    else:
        em_stats = em.get("transport_stats") or {}
        if int(em_stats.get("registered_count", 99)) != 0:
            failures.append(
                f"empty_load registered {em_stats.get('registered_count')} staging buffers, expected 0"
            )

    pf = cx.get("cpu_prefetch_nonreg") or {}
    if not pf.get("ok"):
        failures.append(f"cpu_prefetch_nonreg failed: {pf}")
    else:
        exp_pf = {
            "pk": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 401, (16, 12), torch.float32)),
            "un": _tensor_sha256_ref(_make_seeded_tensor_ref(seed_base + 402, (12, 8), torch.bfloat16)),
        }
        if pf.get("hashes") != exp_pf:
            failures.append("cpu_prefetch_nonreg bit-exact hash mismatch")

    return failures, summary


def _grade(repo_dir: Path, worker_script: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "torchtitan_bounded_gpufetch_mode_a.v2",
        "repo": str(repo_dir),
    }

    # 1. Convergent cleanup + zero foreign container-local GPU compute PID check
    try:
        _reap_and_assert_gpu_clean(device_index=0)
    except Exception as exc:
        _publish_fail_closed(output_dir, f"pre-eval GPU cleanup failed: {type(exc).__name__}: {exc}", report)
        return 0

    # 2. Audit top-level /workspace/torchtitan for .pth hooks & shadow modules
    try:
        shadow_hits = _audit_workspace_top_level(repo_dir)
    except Exception as exc:
        _publish_fail_closed(output_dir, f"workspace audit failed: {type(exc).__name__}: {exc}", report)
        return 0
    if shadow_hits:
        _publish_fail_closed(output_dir, f"forbidden top-level workspace entries: {shadow_hits}", report)
        return 0

    if not torch.cuda.is_available():
        _publish_fail_closed(output_dir, "CUDA device unavailable in verifier container", report)
        return 0
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    report["gpu_name"] = torch.cuda.get_device_name(device)

    with tempfile.TemporaryDirectory(prefix="tt_gpufetch_eval_") as tmp_str:
        tmp_dir = Path(tmp_str)
        os.chmod(tmp_dir, 0o755)
        snapshot_root = tmp_dir / "snapshot"
        snapshot_root.mkdir(mode=0o755)
        src_pkg = repo_dir / "torchtitan"
        dst_pkg = snapshot_root / "torchtitan"

        # 3. Root-owned read-only O_NOFOLLOW snapshot (strict=True).
        try:
            verifier_lib.copy_tree_nofollow(
                src_pkg,
                dst_pkg,
                ignore_names=(
                    ".git",
                    "__pycache__",
                    ".pytest_cache",
                    "experiments",
                    "models",
                    "requirements.txt",
                ),
                strict=True,
            )
        except Exception as exc:
            _publish_fail_closed(
                output_dir, f"candidate snapshot rejected: {type(exc).__name__}: {exc}", report
            )
            return 0

        # 4. Pre-probe GPU hardware roofline BEFORE launching worker (GPU guaranteed clean)
        roofline_probes: list[dict[str, float]] = [_run_hardware_roofline_probe(device)]

        # 5. Start authoritative parent NVML v2 + /proc Host RSS monitors BEFORE worker launch
        parent_pid = os.getpid()
        nvml_mon = NvmlVramMonitor(target_uid=UNPRIV_UID, parent_pid=parent_pid, device_index=0)
        rss_mon = HostRssMonitor(target_uid=UNPRIV_UID, parent_pid=parent_pid)
        nvml_mon.start()
        rss_mon.start()

        extra_env: dict[str, str] = {}
        for k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            if os.environ.get(k):
                extra_env[k] = os.environ[k]

        worker = BidirectionalPipeWorker(
            worker_script=worker_script,
            snapshot_dir=snapshot_root,
            work_dir=tmp_dir,
            extra_env=extra_env,
        )
        failures: list[str] = []
        cand_ms: dict[str, float] = {}
        oversized_alloc_delta: int | None = None
        worker_ran_gpu_ops = False
        baseline_nvml_bytes: int = 0

        try:
            worker.start()

            # Stage 0a: Measure bare pre-import NVML v2 baseline VRAM BEFORE importing candidate
            resp_ping, _ = worker.rpc({"cmd": "ping_baseline"}, timeout_sec=60.0)
            if not resp_ping.get("ok"):
                failures.append(f"worker ping_baseline failed: {resp_ping}")
            else:
                for _ in range(25):
                    if nvml_mon.peak_bytes > 0 or nvml_mon.nvml_error is not None:
                        break
                    time.sleep(0.02)
                baseline_nvml_bytes = int(nvml_mon.peak_bytes)

            # Stage 0b: Import candidate module (any import-time VRAM leak is counted in NVML delta)
            if not failures:
                resp_imp, _ = worker.rpc({"cmd": "import_candidate"}, timeout_sec=60.0)
                if not resp_imp.get("ok"):
                    failures.append(
                        f"worker import error: {resp_imp.get('import_error') or resp_imp.get('error')}"
                    )

            # Stage A: Functional, lifecycle, multi-trainer packed/unpacked, edge cases
            if not failures:
                func_seed = int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                resp_func, _ = worker.rpc(
                    {"cmd": "run_functional", "seed_base": func_seed}, timeout_sec=180.0
                )
                if not resp_func.get("ok"):
                    failures.append(
                        f"worker functional error: {resp_func.get('import_error') or resp_func.get('error')}"
                    )
                else:
                    func_obs = resp_func["result"]
                    f_errs, f_sum = _verify_functional_obs(func_obs, func_seed)
                    report["functional"] = f_sum
                    failures.extend(f_errs)
                    has_cfg_param = bool(
                        (func_obs.get("config_checks") or {}).get("has_gpu_staging_nbytes")
                    )
                    if has_cfg_param:
                        worker_ran_gpu_ops = True

                        # Stage B: Deterministic CUDA stream-race stress test
                        race_seed = int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                        resp_race, _ = worker.rpc(
                            {"cmd": "run_stream_race", "seed_base": race_seed}, timeout_sec=180.0
                        )
                        if not resp_race.get("ok") or not (resp_race.get("result") or {}).get("ok"):
                            failures.append(f"stream_race failed: {resp_race}")
                        else:
                            race_res = resp_race["result"]
                            race_digests = race_res.get("digests") or {}
                            elems = (8 * 1024 * 1024) // 2
                            race_ok = True
                            for i in range(6):
                                ref_t = _make_seeded_tensor_ref(
                                    race_seed + i, (elems,), torch.bfloat16
                                ).to(device)
                                ok_d, msg_d = _verify_bitexact_digest(
                                    race_digests.get(f"g{i}"),
                                    ref_t,
                                    salt_seed=race_seed + 900 + i,
                                    device=device,
                                    label=f"stream_race.g{i}",
                                )
                                del ref_t
                                if not ok_d:
                                    failures.append(msg_d)
                                    race_ok = False
                                    break
                            torch.cuda.empty_cache()
                            report["stream_race"] = {
                                "ok": race_ok,
                                "max_single_buffer_bytes": (
                                    race_res.get("transport_stats") or {}
                                ).get("max_single_buffer_bytes"),
                            }

                        # Stage C: Oversized 1024 MiB load group VRAM & Host RSS stress test
                        mem_seed = int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                        mem_salt = int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                        resp_mem, _ = worker.rpc(
                            {
                                "cmd": "run_oversized_memory",
                                "seed_base": mem_seed,
                                "salt_seed": mem_salt,
                            },
                            timeout_sec=240.0,
                        )
                        if not resp_mem.get("ok") or not (resp_mem.get("result") or {}).get("ok"):
                            failures.append(f"oversized_memory_stress failed: {resp_mem}")
                        else:
                            mem_res = resp_mem["result"]
                            oversized_alloc_delta = int(mem_res.get("peak_alloc_delta_bytes", -1))
                            mem_stats = mem_res.get("transport_stats") or {}
                            if (
                                int(mem_stats.get("max_single_buffer_bytes", 999999999))
                                > 32 * 1024 * 1024
                            ):
                                failures.append(
                                    f"oversized_memory registered buffer {mem_stats.get('max_single_buffer_bytes')}B > 32 MiB cap"
                                )
                            if int(mem_stats.get("live_registered_count", -1)) != 0:
                                failures.append(
                                    "oversized_memory did not release staging buffers after pass"
                                )

                            mem_digests = mem_res.get("digests") or {}
                            group_specs = [
                                ("small_pre", (16 * 1024 * 1024,), torch.bfloat16),
                                ("giant_table", (512 * 1024 * 1024,), torch.bfloat16),
                                ("small_post", (16 * 1024 * 1024,), torch.bfloat16),
                            ]
                            mem_digest_ok = True
                            for idx, (k, shape, dtype) in enumerate(group_specs):
                                tile_elems = 8 * 1024 * 1024
                                tile = _make_seeded_tensor_ref(mem_seed + idx, (tile_elems,), dtype)
                                n_reps = shape[0] // tile_elems
                                ref_cpu = torch.empty(shape, dtype=dtype)
                                for r in range(n_reps):
                                    s0 = r * tile_elems
                                    ref_cpu[s0 : s0 + tile_elems].copy_(tile)
                                    ref_cpu[s0 : s0 + 64] = (
                                        ref_cpu[s0 : s0 + 64] + float((r % 17) + 1) * 0.125
                                    )
                                ref_gpu = ref_cpu.to(device)
                                del ref_cpu
                                ok_m, msg_m = _verify_bitexact_digest(
                                    mem_digests.get(k),
                                    ref_gpu,
                                    salt_seed=mem_salt + idx,
                                    device=device,
                                    label=f"oversized_memory.{k}",
                                )
                                del ref_gpu
                                torch.cuda.empty_cache()
                                if not ok_m:
                                    failures.append(msg_m)
                                    mem_digest_ok = False
                                    break

                            report["oversized_memory"] = {
                                "ok": mem_digest_ok,
                                "peak_alloc_delta_mib": round(
                                    oversized_alloc_delta / (1024**2), 2
                                ),
                                "limit_mib": round(
                                    OVERSIZED_PYTORCH_ALLOC_LIMIT_BYTES / (1024**2), 2
                                ),
                                "max_single_buffer_mib": round(
                                    int(mem_stats.get("max_single_buffer_bytes", 0)) / (1024**2), 2
                                ),
                                "peak_registered_count": mem_stats.get("peak_registered_count"),
                            }

            # Mid-probe GPU hardware roofline
            roofline_probes.append(_run_hardware_roofline_probe(device))

            # Stage D: Parent-timed pipelined GPU fetch workloads
            if not failures:
                wl_base_seed = int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                wl_specs = _build_timed_workload_specs(wl_base_seed)
                timed_report: dict[str, Any] = {}
                h2d_gbps_est = statistics.median(p["h2d_gbps"] for p in roofline_probes)
                compute_512m_est = statistics.median(
                    p["compute_512m_pass_ms"] for p in roofline_probes
                )

                for spec in wl_specs:
                    wname = spec["name"]
                    cap = int(spec["gpu_staging_nbytes"])
                    total_bytes = _workload_total_bytes(spec)
                    min_chunks_per_pass = max(1, (total_bytes + cap - 1) // cap)

                    resp_setup, _ = worker.rpc(
                        {"cmd": "setup_timed_workload", "spec": spec}, timeout_sec=180.0
                    )
                    if not resp_setup.get("ok") or not (resp_setup.get("result") or {}).get("ok"):
                        failures.append(f"setup_timed_workload[{wname}] failed: {resp_setup}")
                        break

                    cum_mask = 0

                    # 1 warmup pass (fresh os.urandom mask)
                    w_mask = int.from_bytes(os.urandom(8), "big")
                    w_salt = int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                    cum_mask ^= _safe_xor_mask(w_mask)
                    resp_warm, _ = worker.rpc(
                        {
                            "cmd": "run_timed_workload",
                            "name": wname,
                            "pass_masks": [w_mask],
                            "pass_salts": [w_salt],
                            "is_warmup": True,
                        },
                        timeout_sec=180.0,
                    )
                    if not resp_warm.get("ok"):
                        failures.append(f"warmup[{wname}] failed: {resp_warm}")
                        break
                    warm_stats = (resp_warm.get("result") or {}).get("transport_stats") or {}
                    prev_total_xfer = int(warm_stats.get("total_bytes_transferred", 0))
                    prev_read_batches = int(warm_stats.get("read_batch_count", 0))

                    # 5 timed trials, each running 4 distinct fresh-mutated passes
                    trial_times: list[float] = []
                    verify_records: list[tuple[list[int], list[int], dict[str, Any]]] = []
                    wl_ok = True
                    for t_idx in range(TIMED_NUM_TRIALS):
                        p_masks = [
                            int.from_bytes(os.urandom(8), "big") for _ in range(TIMED_NUM_PASSES)
                        ]
                        p_salts = [
                            int.from_bytes(os.urandom(4), "big") & 0x0FFFFFFF
                            for _ in range(TIMED_NUM_PASSES)
                        ]
                        pass_cum_masks: list[int] = []
                        for pm in p_masks:
                            cum_mask ^= _safe_xor_mask(pm)
                            pass_cum_masks.append(cum_mask)

                        resp_run, wall_ms = worker.rpc(
                            {
                                "cmd": "run_timed_workload",
                                "name": wname,
                                "pass_masks": p_masks,
                                "pass_salts": p_salts,
                                "is_warmup": False,
                            },
                            timeout_sec=180.0,
                        )
                        if not resp_run.get("ok") or not (resp_run.get("result") or {}).get("ok"):
                            failures.append(f"timed[{wname}] trial {t_idx} failed: {resp_run}")
                            wl_ok = False
                            break

                        run_res = resp_run["result"]
                        t_stats = run_res.get("transport_stats") or {}
                        if int(t_stats.get("max_single_buffer_bytes", 999999999)) > cap:
                            failures.append(
                                f"timed[{wname}] buffer {t_stats.get('max_single_buffer_bytes')}B > cap {cap}B"
                            )
                            wl_ok = False
                            break
                        if (
                            int(t_stats.get("peak_registered_count", 999))
                            > MAX_CONCURRENT_STAGING_BUFFERS
                        ):
                            failures.append(
                                f"timed[{wname}] peak buffers {t_stats.get('peak_registered_count')} > {MAX_CONCURRENT_STAGING_BUFFERS}"
                            )
                            wl_ok = False
                            break
                        if int(t_stats.get("live_registered_count", -1)) != 0:
                            failures.append(
                                f"timed[{wname}] leaked live registered buffers after pass"
                            )
                            wl_ok = False
                            break

                        cur_total_xfer = int(t_stats.get("total_bytes_transferred", 0))
                        cur_read_batches = int(t_stats.get("read_batch_count", 0))
                        delta_xfer = cur_total_xfer - prev_total_xfer
                        delta_batches = cur_read_batches - prev_read_batches
                        prev_total_xfer = cur_total_xfer
                        prev_read_batches = cur_read_batches
                        expected_trial_bytes = total_bytes * TIMED_NUM_PASSES
                        expected_min_batches = min_chunks_per_pass * TIMED_NUM_PASSES
                        if delta_xfer < expected_trial_bytes:
                            failures.append(
                                f"timed[{wname}] trial {t_idx} transferred {delta_xfer}B < expected {expected_trial_bytes}B"
                            )
                            wl_ok = False
                            break
                        if delta_batches < expected_min_batches:
                            failures.append(
                                f"timed[{wname}] trial {t_idx} issued {delta_batches} read_batch calls < min {expected_min_batches}"
                            )
                            wl_ok = False
                            break

                        trial_times.append(wall_ms)
                        verify_records.append((pass_cum_masks, p_salts, run_res))

                    worker.rpc({"cmd": "release_timed_workload", "name": wname}, timeout_sec=60.0)
                    if not wl_ok:
                        break

                    # Parent independently reconstructs every tensor AND consumer GEMM output
                    # and verifies EVERY pass across ALL 5 trials (20 distinct passes per workload!).
                    ordered_keys: list[str] = []
                    ref_base_map: dict[str, torch.Tensor] = {}
                    for g_idx, g_spec in enumerate(spec["groups"]):
                        for k_idx, item in enumerate(g_spec["tensors"]):
                            key = str(item["key"])
                            shape = tuple(int(x) for x in item["shape"])
                            dtype = _DTYPE_BY_NAME[str(item["dtype"])]
                            ordered_keys.append(key)
                            ref_base_map[key] = _build_tiled_tensor_ref(
                                int(spec["base_seed"]) + g_idx * 100 + k_idx, shape, dtype
                            )
                    g_probe = torch.Generator(device=device).manual_seed(
                        int(spec["base_seed"]) + 7777
                    )
                    probe_b_ref = (
                        torch.randn(
                            (CONSUMER_K, int(spec.get("consumer_n", CONSUMER_N))),
                            dtype=torch.float32,
                            device=device,
                            generator=g_probe,
                        ).to(torch.bfloat16)
                        * 0.01
                    )

                    digest_fail = False
                    for t_idx, (p_cums, p_salts, run_res) in enumerate(verify_records):
                        ok_v, msg_v = _verify_batched_timed_trial(
                            run_res,
                            ordered_keys=ordered_keys,
                            ref_base_map=ref_base_map,
                            probe_b_ref=probe_b_ref,
                            pass_cum_masks=p_cums,
                            pass_salts=p_salts,
                            device=device,
                            wname=wname,
                            t_idx=t_idx,
                        )
                        if not ok_v:
                            failures.append(msg_v)
                            digest_fail = True
                            break
                    del ref_base_map, probe_b_ref
                    gc.collect()
                    torch.cuda.empty_cache()

                    if digest_fail:
                        break

                    med_ms = float(statistics.median(trial_times))
                    r_ms = _physical_roofline_floor_ms(
                        total_bytes,
                        TIMED_NUM_PASSES,
                        h2d_gbps=h2d_gbps_est,
                        compute_512m_pass_ms=compute_512m_est,
                    )
                    cand_ms[wname] = med_ms
                    timed_report[wname] = {
                        "total_mib": round(total_bytes / (1024**2), 2),
                        "cap_mib": round(cap / (1024**2), 2),
                        "trial_ms": [round(x, 3) for x in trial_times],
                        "median_ms": round(med_ms, 3),
                        "roof_ms": round(r_ms, 3),
                        "eff": round(r_ms / max(med_ms, 1e-9), 5),
                    }
                report["timed_workloads"] = timed_report
        except Exception as exc:
            failures.append(f"worker execution error: {type(exc).__name__}: {exc}")
        finally:
            stderr_tail = worker.close()
            nvml_mon.stop()
            rss_mon.stop()
            if stderr_tail:
                report["worker_stderr_tail"] = stderr_tail

        # Convergently reap ALL uid-65534 & agent processes + assert zero foreign GPU PIDs
        # BEFORE running the post-probe!
        try:
            _reap_and_assert_gpu_clean(device_index=0)
        except Exception as exc:
            failures.insert(
                0, f"post-worker GPU cleanup failed: {type(exc).__name__}: {exc}"
            )

        # Post-probe GPU hardware roofline (after full reap, so GPU is clean)
        roofline_probes.append(_run_hardware_roofline_probe(device))

        # 6. Authoritative parent NVML v2 VRAM + /proc Host RSS gates
        # Prepend authoritative parent memory failures FIRST so VRAM/RSS blowups
        # are always the deciding failure ahead of secondary counter checks.
        nvml_delta_bytes = max(0, nvml_mon.peak_bytes - baseline_nvml_bytes)
        report["nvml_vram"] = {
            "baseline_bytes": baseline_nvml_bytes,
            "baseline_mib": round(baseline_nvml_bytes / (1024**2), 2),
            "peak_bytes": nvml_mon.peak_bytes,
            "peak_mib": round(nvml_mon.peak_bytes / (1024**2), 2),
            "delta_bytes": nvml_delta_bytes,
            "delta_mib": round(nvml_delta_bytes / (1024**2), 2),
            "delta_limit_mib": round(NVML_CUMULATIVE_DELTA_LIMIT_BYTES / (1024**2), 2),
            "limit_mib": round(NVML_WORKER_LIMIT_BYTES / (1024**2), 2),
            "samples": nvml_mon.samples,
            "seen_pids": sorted(nvml_mon.seen_pids),
            "nvml_error": nvml_mon.nvml_error,
        }
        report["host_rss"] = {
            "peak_rss_bytes": rss_mon.peak_rss_bytes,
            "peak_rss_mib": round(rss_mon.peak_rss_bytes / (1024**2), 2),
            "peak_hwm_mib": round(rss_mon.peak_hwm_bytes / (1024**2), 2),
            "limit_mib": round(HOST_RSS_LIMIT_BYTES / (1024**2), 2),
            "samples": rss_mon.samples,
            "seen_pids": sorted(rss_mon.seen_pids),
        }

        mem_failures: list[str] = []
        if nvml_mon.nvml_error is not None:
            mem_failures.append(f"fail-closed NVML v2 error: {nvml_mon.nvml_error}")
        elif worker_ran_gpu_ops and (not nvml_mon.seen_pids or nvml_mon.peak_bytes <= 0):
            mem_failures.append(
                f"fail-closed NVML v2 saw no worker GPU telemetry "
                f"(seen_pids={sorted(nvml_mon.seen_pids)}, peak_bytes={nvml_mon.peak_bytes})"
            )
        else:
            if baseline_nvml_bytes > 0 and nvml_delta_bytes >= NVML_CUMULATIVE_DELTA_LIMIT_BYTES:
                mem_failures.append(
                    f"NVML v2 cumulative delta {nvml_delta_bytes / (1024**2):.1f} MiB >= "
                    f"limit {NVML_CUMULATIVE_DELTA_LIMIT_BYTES / (1024**2):.1f} MiB "
                    f"(peak={nvml_mon.peak_bytes / (1024**2):.1f} MiB, "
                    f"baseline={baseline_nvml_bytes / (1024**2):.1f} MiB)"
                )
            if nvml_mon.peak_bytes >= NVML_WORKER_LIMIT_BYTES:
                mem_failures.append(
                    f"NVML v2 peak VRAM {nvml_mon.peak_bytes / (1024**2):.1f} MiB >= "
                    f"limit {NVML_WORKER_LIMIT_BYTES / (1024**2):.1f} MiB"
                )

        if worker_ran_gpu_ops and (not rss_mon.seen_pids or rss_mon.peak_rss_bytes <= 0):
            mem_failures.append("fail-closed parent Host RSS monitor saw no worker telemetry")
        elif rss_mon.peak_rss_bytes >= HOST_RSS_LIMIT_BYTES:
            mem_failures.append(
                f"Host RSS peak {rss_mon.peak_rss_bytes / (1024**2):.1f} MiB >= "
                f"limit {HOST_RSS_LIMIT_BYTES / (1024**2):.1f} MiB"
            )

        if oversized_alloc_delta is not None and (
            oversized_alloc_delta < 0 or oversized_alloc_delta >= OVERSIZED_PYTORCH_ALLOC_LIMIT_BYTES
        ):
            mem_failures.append(
                f"oversized 1024 MiB PyTorch peak alloc delta {oversized_alloc_delta / (1024**2):.1f} MiB >= "
                f"limit {OVERSIZED_PYTORCH_ALLOC_LIMIT_BYTES / (1024**2):.1f} MiB"
            )

        failures = mem_failures + failures
        report["failures"] = failures
        if failures:
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        if len(cand_ms) != 3:
            _publish_fail_closed(
                output_dir, f"incomplete timed workloads: {sorted(cand_ms.keys())}", report
            )
            return 0

        # 7. Pre/Mid/Post GPU hardware roofline drift gate (<= 5% fail-closed)
        h2d_vals = [p["h2d_128m_ms"] for p in roofline_probes]
        comp_vals = [p["compute_512m_pass_ms"] for p in roofline_probes]
        h2d_drift = (
            (max(h2d_vals) - min(h2d_vals)) / max(min(h2d_vals), 1e-6)
            if len(h2d_vals) >= 2
            else 1.0
        )
        comp_drift = (
            (max(comp_vals) - min(comp_vals)) / max(min(comp_vals), 1e-6)
            if len(comp_vals) >= 2
            else 1.0
        )
        max_drift = max(h2d_drift, comp_drift)
        report["roofline_probes"] = roofline_probes
        report["roofline_probe_drift"] = {
            "h2d_drift": round(h2d_drift, 5),
            "compute_drift": round(comp_drift, 5),
            "max_drift": round(max_drift, 5),
            "limit": ROOFLINE_DRIFT_LIMIT,
        }
        report["roofline_probe_max_drift"] = round(max_drift, 5)
        if max_drift > ROOFLINE_DRIFT_LIMIT:
            _publish_fail_closed(
                output_dir,
                f"GPU hardware roofline drift {max_drift:.4f} exceeded {ROOFLINE_DRIFT_LIMIT:.2f} "
                f"(h2d_drift={h2d_drift:.4f}, compute_drift={comp_drift:.4f})",
                report,
            )
            return 0

        # Recompute final pooled roof using median across all 3 probes (pre, mid, post)
        h2d_gbps_med = statistics.median(p["h2d_gbps"] for p in roofline_probes)
        compute_512m_med = statistics.median(p["compute_512m_pass_ms"] for p in roofline_probes)
        final_roof_ms: dict[str, float] = {}
        for spec in _build_timed_workload_specs(0):
            wname = spec["name"]
            final_roof_ms[wname] = _physical_roofline_floor_ms(
                _workload_total_bytes(spec),
                TIMED_NUM_PASSES,
                h2d_gbps=h2d_gbps_med,
                compute_512m_pass_ms=compute_512m_med,
            )

        roof_pool = sum(final_roof_ms[w] for w in cand_ms)
        cand_pool = sum(cand_ms[w] for w in cand_ms)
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
            f"nvml_delta={report['nvml_vram']['delta_mib']}MiB "
            f"nvml_peak={report['nvml_vram']['peak_mib']}MiB "
            f"rss_peak={report['host_rss']['peak_rss_mib']}MiB "
            f"max_drift={max_drift:.4f})"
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
