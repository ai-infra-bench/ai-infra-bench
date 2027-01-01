#!/usr/bin/env python3
"""Trusted root grader for trl-async-grpo-triton-sparse-attention.

Architecture:
- Snapshots candidate `/workspace/trl/trl` via strict `copy_tree_nofollow(..., strict=True)`.
- Launches an unprivileged uid=65534 worker via `setpriv --no-new-privs`, `env -i`, `python3 -I`
  over bidirectional parent-owned `O_CLOEXEC` pipes (`verifier_pipe.create_cloexec_pipe`).
- Delivers fresh cryptographic bank seeds ONLY inside the parent-timed `run_timed_bank` RPC
  (no untimed `prepare_bank` precomputation window and NO verification salts sent to the worker);
  worker commits 100% of full `out`, `dQ`, `dK`, `dV` tensors into a parent-owned sealable
  `memfd` (`MFD_ALLOW_SEALING`) inside `t0..t1` (matched 1:1 in parent baseline and ceiling
  timing windows), which the parent immediately seals permanently immutable at `t1`
  (`F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL`, failing closed on `EBUSY`).
- Runs strictly non-overlapping phases: runs the `pre` hardware probe before launching the
  worker, executes all candidate workloads, closes and convergently terminates/reaps ALL
  uid=65534 and agent processes via `verifier_lib.terminate_agent_processes(..., max_rounds=100)`,
  asserts fail-closed `/proc` + NVML v2 GPU quiescence (zero uid=65534 processes and zero
  foreign container GPU compute PIDs) BEFORE every parent baseline/ceiling block and drift probe,
  and verifies 100% of every element of `out`, `dQ`, `dK`, `dV` from the sealed memfds against
  the parent FP32 reference.
- Enforces sub-quadratic memory strictly via authoritative parent-side NVML v2 monitoring
  (whole-run peak AND dedicated first-call large-sequence window peak, never trusting
  worker-reported PyTorch allocator stats) and rejects any candidate spawning secondary
  background processes or extra GPU compute PIDs.
- Atomically publishes smooth continuous [0, 1] roofline rewards at mode 0644 (unlinking
  `rubric.json` on any failure or non-positive score).
"""

from __future__ import annotations

import argparse
import array
import base64
import fcntl
import gc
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
import socket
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib
import verifier_pipe

# Authoritative parent-side NVML v2 sub-quadratic memory gate on a large packed sequence.
# Calibrated on H20: sparse Triton peaks at ~2766-2788 MiB (with active CUDA/Triton context),
# a single dense [24576, 24576] bool mask adds 576 MiB (~3364 MiB > 3100 MiB), and full
# quadratic masked SDPA peaks at ~4320 MiB.
FIRST_CALL_SPEC = (24576, 1024, 16, 2, 256)
NVML_FIRST_CALL_LIMIT_BYTES = 3100 * 1024 * 1024
NVML_VRAM_LIMIT_BYTES = 3100 * 1024 * 1024

ROOFLINE_DRIFT_LIMIT = 0.05  # <= 5% max drift across pre/mid/post wall-clock hardware probes
ROOFLINE_PROBE_SPREAD_LIMIT = 0.12  # <= 12% internal (median - p20) / p20 spread within any probe
ROOFLINE_PROBE_BURST_TFLOPS = (8 * (2 * (4096**3) + 4 * 16 * 8192 * 512 * 256)) / 1e12
ROOFLINE_MIN_EFFECTIVE_TFLOPS = 65.0  # rejects sustained host contention (~125 TFLOP/s uncontended H20)
PHYSICAL_CEILING_FLOOR_RATIO = 0.70  # fail closed if cand_pool_ms < 0.70 * ceil_pool_ms

# Smooth monotonic log-efficiency exponent (no piecewise knees, no hidden speedup cliff).
ROOFLINE_SCORE_GAMMA = 1.05

# Linux memfd sealing constants (kernel-enforced immutability at t1).
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_F_SEAL_SEAL = getattr(fcntl, "F_SEAL_SEAL", 0x0001)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
_F_SEAL_GROW = getattr(fcntl, "F_SEAL_GROW", 0x0004)
_F_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)
_F_SEAL_ALL = _F_SEAL_SEAL | _F_SEAL_SHRINK | _F_SEAL_GROW | _F_SEAL_WRITE

# (name, tokens, keys, hq, hkv, head_dim, bank_size, num_sub_batches)
# bank_size=1, num_sub_batches=5 -> 25 distinct full-tensor sealed memfd rounds (~3.20 GiB total)
# with long-context sparse key widths (K=1024..1536) so attention compute dominates memfd commit.
TIMED_WORKLOADS: tuple[tuple[str, int, int, int, int, int, int, int], ...] = (
    ("qwen4_6144_k1024", 6144, 1024, 16, 2, 256, 1, 5),
    ("qwen4_8192_k1024", 8192, 1024, 16, 2, 256, 1, 5),
    ("qwen4_8192_k1536", 8192, 1536, 16, 2, 256, 1, 5),
    ("gqa_10240_k1536", 10240, 1536, 8, 2, 128, 1, 5),
    ("qwen4_10240_k1536", 10240, 1536, 16, 2, 256, 1, 5),
)

# (name, tokens, keys, hq, hkv, head_dim, dtype, scale, strided, zero_rows)
DIRECT_CASES: tuple[tuple[str, int, int, int, int, int, torch.dtype, float | None, bool, tuple[int, ...]], ...] = (
    ("qwen4_bf16", 200, 70, 16, 2, 256, torch.bfloat16, None, False, ()),
    ("qwen4_fp32", 128, 70, 16, 2, 256, torch.float32, None, False, ()),
    ("gqa_strided_bf16", 173, 53, 4, 2, 64, torch.bfloat16, None, True, ()),
    ("gqa_strided_fp32", 173, 53, 4, 2, 64, torch.float32, None, True, ()),
    ("mha_custom_scale_bf16", 195, 130, 2, 2, 128, torch.bfloat16, 0.125, False, ()),
    ("mha_custom_scale_fp32", 195, 130, 2, 2, 128, torch.float32, 0.125, False, ()),
    ("zero_key_rows_bf16", 36, 16, 8, 2, 128, torch.bfloat16, None, False, (0, 7, 19, 35)),
    ("zero_key_rows_fp32", 36, 16, 8, 2, 128, torch.float32, None, False, (0, 7, 19, 35)),
)

_HDR_STRUCT = struct.Struct(">Q")
_MAX_RESP_BYTES = 128 * 1024 * 1024
_MAX_MEMFD_RESP_BYTES = 64 * 1024
_MAX_STDERR_BYTES = 64 * 1024
MAX_T1_TO_SEAL_MS = 500.0
_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, cmd_fd, obs_fd, memfd_sock_fd = sys.argv[1:6]
sys.path.append(snapshot_dir)
sys.argv = [worker_script, cmd_fd, obs_fd, memfd_sock_fd]
runpy.run_path(worker_script, run_name="__main__")
""".strip()


# ---------------------------------------------------------------------------
# Trusted pure-PyTorch input generation & reference implementations
# ---------------------------------------------------------------------------


def _make_seeded_tree_inputs(
    seed: int,
    tokens: int,
    keys: int,
    hq: int,
    hkv: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Must match worker.py's sealed make_tree_inputs bit-for-bit."""
    g = torch.Generator(device=device).manual_seed(int(seed))
    q = torch.randn((1, hq, tokens, head_dim), dtype=dtype, device=device, generator=g)
    k = torch.randn((1, hkv, tokens, head_dim), dtype=dtype, device=device, generator=g)
    v = torch.randn((1, hkv, tokens, head_dim), dtype=dtype, device=device, generator=g)
    dout = torch.randn((1, tokens, hq, head_dim), dtype=dtype, device=device, generator=g)

    prefix_len = min(tokens // 8, max(32, keys // 2))
    local_w = min(max(16, keys // 4), max(1, keys - prefix_len))
    c_len = max(0, keys - prefix_len - local_w)

    rows = torch.arange(tokens, device=device, dtype=torch.int64)[:, None]
    col_a = torch.arange(prefix_len, device=device, dtype=torch.int64)[None, :]
    pool_a = torch.where(col_a <= rows, col_a, -1)

    start_b = torch.clamp(rows - local_w + 1, min=prefix_len)
    col_b = start_b + torch.arange(local_w, device=device, dtype=torch.int64)[None, :]
    pool_b = torch.where(col_b <= rows, col_b, -1)

    parts = [pool_a]
    if c_len > 0:
        span = torch.clamp(start_b - prefix_len, min=0)
        j = torch.arange(c_len, device=device, dtype=torch.int64)[None, :]
        safe_span = torch.clamp(span, min=1)
        step_pos = torch.div(j * safe_span, c_len, rounding_mode="floor")
        off = torch.remainder(torch.randint(0, 1000003, (tokens, 1), device=device, generator=g), safe_span)
        wide = prefix_len + torch.remainder(step_pos + off, safe_span)
        narrow = torch.where(j < span, prefix_len + j, -1)
        pool_c = torch.where(span >= c_len, wide, narrow)
        parts.append(pool_c)
    parts.append(pool_b)

    idx = torch.cat(parts, dim=1)
    drop_mask = (torch.rand((tokens, keys), device=device, generator=g) < 0.10) & (idx != rows)
    idx = torch.where(drop_mask, -1, idx)
    perm = torch.randperm(keys, device=device, generator=g)
    idx = torch.index_select(idx, 1, perm).unsqueeze(0).contiguous()
    return q, k, v, idx, dout


def _make_random_direct_indices(
    tokens: int, keys: int, gen: torch.Generator, zero_rows: tuple[int, ...] = ()
) -> torch.Tensor:
    indices = torch.full((tokens, keys), -1, dtype=torch.long)
    zero_set = set(zero_rows)
    for i in range(tokens):
        if i in zero_set:
            continue
        k_pick = int(torch.randint(1, min(i + 1, keys) + 1, (), generator=gen).item())
        picked = torch.randperm(i + 1, generator=gen)[:k_pick]
        slots = torch.randperm(keys, generator=gen)[:k_pick]
        indices[i, slots] = picked
    return indices.unsqueeze(0)


def _reference_fp64_masked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    dout: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP64 masked SDPA forward + backward with exact NaN-free zero-key row handling."""
    tokens = q.shape[2]
    idx0 = indices[0]
    mask = torch.zeros((tokens, tokens + 1), dtype=torch.bool, device=q.device)
    mask.scatter_(1, idx0.masked_fill(idx0 < 0, tokens), True)
    mask = mask[:, :tokens]
    has_key = mask.any(dim=1)
    mask_safe = mask.clone()
    if not bool(has_key.all().item()):
        mask_safe[~has_key, 0] = True

    rq = q.detach().double().requires_grad_(True)
    rk = k.detach().double().requires_grad_(True)
    rv = v.detach().double().requires_grad_(True)
    out = F.scaled_dot_product_attention(
        rq, rk, rv, attn_mask=mask_safe, scale=scale, enable_gqa=True
    ).transpose(1, 2)
    out = out * has_key.view(1, tokens, 1, 1).double()
    out.backward(dout.detach().double())
    assert rq.grad is not None and rk.grad is not None and rv.grad is not None
    return out.detach(), rq.grad.detach(), rk.grad.detach(), rv.grad.detach()


def _reference_chunked_gather_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    dout: torch.Tensor,
    scale: float,
    *,
    q_chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sub-quadratic exact FP32 gathered-key forward + backward reference (never materializes [T, T])."""
    _, hq, tokens, head_dim = q.shape
    hkv = k.shape[1]
    group = hq // hkv

    qf = q[0].float().view(hkv, group, tokens, head_dim)
    kf = k[0].float()
    vf = v[0].float()
    dof = dout[0].float().permute(1, 0, 2).view(hkv, group, tokens, head_dim)
    idx0 = indices[0].long()

    out_f = torch.empty((hkv, group, tokens, head_dim), dtype=torch.float32, device=q.device)
    dq_f = torch.empty((hkv, group, tokens, head_dim), dtype=torch.float32, device=q.device)
    dk_f = torch.zeros((hkv, tokens, head_dim), dtype=torch.float32, device=q.device)
    dv_f = torch.zeros((hkv, tokens, head_dim), dtype=torch.float32, device=q.device)

    with torch.no_grad():
        for s in range(0, tokens, q_chunk):
            e = min(s + q_chunk, tokens)
            idx_c = idx0[s:e]
            valid = idx_c >= 0
            idx_safe = idx_c.clamp(min=0)

            qc = qf[:, :, s:e, :].permute(0, 2, 1, 3)
            doc = dof[:, :, s:e, :].permute(0, 2, 1, 3)
            kc = kf[:, idx_safe, :]
            vc = vf[:, idx_safe, :]

            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale
            scores.masked_fill_(~valid[None, :, None, :], float("-inf"))
            max_s = scores.max(dim=-1, keepdim=True).values
            max_s = torch.where(torch.isfinite(max_s), max_s, torch.zeros_like(max_s))
            exp_s = torch.exp(scores - max_s) * valid[None, :, None, :].float()
            denom = exp_s.sum(dim=-1, keepdim=True)
            probs = exp_s / torch.where(denom > 0, denom, torch.ones_like(denom))

            out_c = torch.matmul(probs, vc)
            out_f[:, :, s:e, :] = out_c.permute(0, 2, 1, 3)

            dp = torch.matmul(doc, vc.transpose(-1, -2))
            delta = (out_c * doc).sum(dim=-1, keepdim=True)
            ds = probs * (dp - delta)

            dq_c = torch.matmul(ds, kc) * scale
            dq_f[:, :, s:e, :] = dq_c.permute(0, 2, 1, 3)

            dk_c = torch.matmul(ds.transpose(-1, -2), qc) * scale
            dv_c = torch.matmul(probs.transpose(-1, -2), doc)

            flat_valid = valid.reshape(-1)
            if bool(flat_valid.any().item()):
                flat_idx = idx_safe.reshape(-1)[flat_valid]
                dk_flat = dk_c.reshape(hkv, -1, head_dim)[:, flat_valid, :]
                dv_flat = dv_c.reshape(hkv, -1, head_dim)[:, flat_valid, :]
                dk_f.index_add_(1, flat_idx, dk_flat)
                dv_f.index_add_(1, flat_idx, dv_flat)

    out_ret = out_f.reshape(hq, tokens, head_dim).transpose(0, 1).unsqueeze(0)
    dq_ret = dq_f.reshape(hq, tokens, head_dim).unsqueeze(0)
    dk_ret = dk_f.unsqueeze(0)
    dv_ret = dv_f.unsqueeze(0)
    return out_ret, dq_ret, dk_ret, dv_ret


def _baseline_masked_sdpa_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    dout: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trusted replica of unmodified Base masked SDPA forward + backward (cuDNN disabled for D=256)."""
    tokens = q.shape[2]
    idx0 = indices[0]
    mask = torch.zeros((tokens, tokens + 1), dtype=torch.bool, device=q.device)
    mask.scatter_(1, idx0.masked_fill(idx0 < 0, tokens), True)
    mask = mask[:, :tokens]

    bq = q.detach().requires_grad_(True)
    bk = k.detach().requires_grad_(True)
    bv = v.detach().requires_grad_(True)
    prev_cudnn = bool(torch.backends.cuda.cudnn_sdp_enabled())
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        out = F.scaled_dot_product_attention(
            bq, bk, bv, attn_mask=mask, scale=scale, enable_gqa=True
        ).transpose(1, 2)
        out.backward(dout)
    finally:
        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)
    assert bq.grad is not None and bk.grad is not None and bv.grad is not None
    return out.detach(), bq.grad.detach(), bk.grad.detach(), bv.grad.detach()


def _ceiling_contiguous_sdpa_fwd_bwd(
    q: torch.Tensor,
    k_ceil: torch.Tensor,
    v_ceil: torch.Tensor,
    dout: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Physical hardware lower bound: unmasked contiguous SDPA on the exact same (T x K_eff) FLOPs."""
    cq = q.detach().requires_grad_(True)
    ck = k_ceil.detach().requires_grad_(True)
    cv = v_ceil.detach().requires_grad_(True)
    out = F.scaled_dot_product_attention(
        cq, ck, cv, scale=scale, enable_gqa=True
    ).transpose(1, 2)
    out.backward(dout)
    assert cq.grad is not None and ck.grad is not None and cv.grad is not None
    return out.detach(), cq.grad.detach(), ck.grad.detach(), cv.grad.detach()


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
        self._fd_sock: socket.socket | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self.foreign_pids: set[int] = set()
        self.max_t1_to_seal_ms: float = 0.0
        self.last_term_worker: dict[str, Any] = {
            "converged": True,
            "rounds": 0,
            "killed_pids": [],
            "exempt_pids": [],
        }

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    def start(self) -> None:
        scratch = self._work_dir / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        os.chown(scratch, self._uid, self._gid)
        os.chmod(scratch, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        fd_parent, fd_child = socket.socketpair(
            socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC
        )
        self._cmd_w = cmd_w
        self._obs_r = obs_r
        self._fd_sock = fd_parent
        child_sock_fd = fd_child.fileno()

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
            str(child_sock_fd),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(scratch),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w, child_sock_fd),
                start_new_session=True,
            )
        finally:
            os.close(cmd_r)
            os.close(obs_w)
            fd_child.close()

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

    def _assert_obs_pipe_empty(self) -> None:
        """Fail closed if any unsolicited bytes sit on the observation pipe before a command."""
        assert self._obs_r >= 0
        sel = selectors.DefaultSelector()
        sel.register(self._obs_r, selectors.EVENT_READ)
        try:
            if sel.select(timeout=0.0):
                raise RuntimeError("unsolicited bytes present on observation pipe before command")
        finally:
            sel.close()

    def _scan_foreign_uid_pids(self) -> list[int]:
        worker_pid = None if self._proc is None else self._proc.pid
        live = _live_pids_for_uid(self._uid, exempt_keepalive=False)
        return [pid for pid in live if worker_pid is None or pid != worker_pid]

    def _send_and_recv_raw(
        self,
        payload: dict[str, Any],
        *,
        timeout_sec: float,
        max_resp_bytes: int,
        memfd_to_seal: int | None = None,
        expected_memfd_bytes: int | None = None,
    ) -> tuple[bytes, str, float]:
        """Send one nonce-authenticated command, enforce frame cap before read/decode,
        and (when memfd_to_seal is provided) apply F_ADD_SEALS strictly BEFORE t1 and
        BEFORE any JSON decoding.
        """
        if self._proc is None or self._cmd_w < 0 or self._obs_r < 0:
            raise RuntimeError("worker not started")
        self._assert_obs_pipe_empty()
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
        if resp_len <= 0 or resp_len > max_resp_bytes:
            raise RuntimeError(f"invalid response frame length: {resp_len} (max={max_resp_bytes})")
        raw = self._read_exact_with_timeout(resp_len, deadline)
        t_ack = time.perf_counter()

        if memfd_to_seal is not None:
            # Seal memfd permanently immutable IMMEDIATELY after the last response byte,
            # strictly BEFORE stamping t1 and BEFORE raw.decode()/json.loads().
            try:
                fcntl.fcntl(memfd_to_seal, _F_ADD_SEALS, _F_SEAL_ALL)
                seals = fcntl.fcntl(memfd_to_seal, _F_GET_SEALS)
            except OSError as exc:
                raise RuntimeError(
                    f"memfd sealing failed before t1 (candidate retained writable mapping?): {exc}"
                ) from exc
            if (seals & _F_SEAL_ALL) != _F_SEAL_ALL:
                raise RuntimeError(f"memfd seals incomplete: got 0x{seals:x}, expected 0x{_F_SEAL_ALL:x}")
            if expected_memfd_bytes is not None and os.fstat(memfd_to_seal).st_size != expected_memfd_bytes:
                raise RuntimeError(
                    f"memfd size mismatch after sealing: got {os.fstat(memfd_to_seal).st_size}, "
                    f"expected {expected_memfd_bytes}"
                )
            t_sealed = time.perf_counter()
            t1_to_seal_ms = (t_sealed - t_ack) * 1000.0
            if t1_to_seal_ms > self.max_t1_to_seal_ms:
                self.max_t1_to_seal_ms = t1_to_seal_ms
            if t1_to_seal_ms > MAX_T1_TO_SEAL_MS:
                raise RuntimeError(
                    f"memfd sealing latency {t1_to_seal_ms:.2f}ms exceeded limit {MAX_T1_TO_SEAL_MS:.1f}ms"
                )
            t1 = t_sealed
        else:
            t1 = t_ack

        return raw, nonce, (t1 - t0) * 1000.0

    def rpc(
        self,
        payload: dict[str, Any],
        *,
        timeout_sec: float = 240.0,
        max_resp_bytes: int = _MAX_RESP_BYTES,
    ) -> tuple[dict[str, Any], float]:
        """Send one nonce-authenticated command and return (response, parent_wall_ms)."""
        raw, nonce, wall_ms = self._send_and_recv_raw(
            payload, timeout_sec=timeout_sec, max_resp_bytes=max_resp_bytes
        )
        resp = json.loads(raw.decode("utf-8"))
        if not isinstance(resp, dict) or resp.get("cmd_nonce") != nonce:
            raise RuntimeError("worker response cmd_nonce missing or mismatch")
        return resp, wall_ms

    def rpc_with_memfd(
        self,
        payload: dict[str, Any],
        *,
        total_bytes: int,
        timeout_sec: float = 240.0,
    ) -> tuple[dict[str, Any], float, int]:
        """Create a fresh parent-owned sealable memfd, pass it to worker via SCM_RIGHTS,
        run the parent-timed RPC with a <=64 KiB response cap, seal the memfd immutable
        BEFORE t1 and BEFORE JSON decode, and fail closed on any foreign uid-65534 PID.
        """
        if self._proc is None or self._cmd_w < 0 or self._obs_r < 0 or self._fd_sock is None:
            raise RuntimeError("worker not started")
        pre_foreign = self._scan_foreign_uid_pids()
        if pre_foreign:
            self.foreign_pids.update(pre_foreign)
            raise RuntimeError(
                f"foreign_uid_process_detected: pre-rpc uid={self._uid} pids={sorted(self.foreign_pids)}"
            )
        memfd = os.memfd_create("trl_sparse_out", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        try:
            os.ftruncate(memfd, total_bytes)
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(memfd, 0, total_bytes)
                except OSError:
                    pass
            self._fd_sock.sendmsg(
                [b"M"],
                [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [memfd]))],
            )
            msg_payload = dict(payload)
            msg_payload["memfd_bytes"] = int(total_bytes)
            raw, nonce, wall_ms = self._send_and_recv_raw(
                msg_payload,
                timeout_sec=timeout_sec,
                max_resp_bytes=_MAX_MEMFD_RESP_BYTES,
                memfd_to_seal=memfd,
                expected_memfd_bytes=total_bytes,
            )
            # Scan /proc for any foreign uid-65534 processes immediately after seal, BEFORE json.loads().
            post_foreign = self._scan_foreign_uid_pids()
            if post_foreign:
                self.foreign_pids.update(post_foreign)
                raise RuntimeError(
                    f"foreign_uid_process_detected: post-seal uid={self._uid} pids={sorted(self.foreign_pids)}"
                )
            resp = json.loads(raw.decode("utf-8"))
            if not isinstance(resp, dict) or resp.get("cmd_nonce") != nonce:
                raise RuntimeError("worker response cmd_nonce missing or mismatch")
            return resp, wall_ms, memfd
        except Exception:
            try:
                os.close(memfd)
            except OSError:
                pass
            raise

    def close(self) -> str:
        """Kill ALL uid-65534 processes FIRST, reap worker, and ONLY THEN drain a bounded stderr tail."""
        stderr_text = ""
        worker_pid = None if self._proc is None else self._proc.pid
        if worker_pid is not None:
            for pid in _live_pids_for_uid(self._uid, exempt_keepalive=False):
                if pid != worker_pid:
                    self.foreign_pids.add(pid)
        if self._fd_sock is not None:
            try:
                self._fd_sock.close()
            except OSError:
                pass
            self._fd_sock = None
        for fd_attr in ("_cmd_w", "_obs_r"):
            fd = getattr(self, fd_attr)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, -1)
        if self._proc is not None:
            # Terminate ALL uid-65534 processes BEFORE wait() or reading stderr so no
            # detached setsid helper holding stderr/memfd can delay teardown or escape detection.
            try:
                term_worker = verifier_lib.terminate_agent_processes(self._uid, max_rounds=100)
                self.last_term_worker = term_worker
                for kpid in term_worker.get("killed_pids", []):
                    if worker_pid is None or int(kpid) != worker_pid:
                        self.foreign_pids.add(int(kpid))
            except Exception:
                pass
            try:
                if self._proc.poll() is None:
                    os.killpg(self._proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            if self._proc.stderr is not None:
                try:
                    err_fd = self._proc.stderr.fileno()
                    os.set_blocking(err_fd, False)
                    chunks: list[bytes] = []
                    total = 0
                    while total < _MAX_STDERR_BYTES:
                        try:
                            chunk = os.read(err_fd, min(8192, _MAX_STDERR_BYTES - total))
                        except BlockingIOError:
                            break
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    if chunks:
                        stderr_text = b"".join(chunks).decode("utf-8", errors="replace")[-2000:]
                except OSError:
                    pass
                finally:
                    try:
                        self._proc.stderr.close()
                    except OSError:
                        pass
            self._proc = None
        return stderr_text


# ---------------------------------------------------------------------------
# Fail-closed NVML v2 parent-side VRAM monitor (PID-tree U uid-65534)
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


def _live_pids_for_uid(target_uid: int, *, exempt_keepalive: bool = False) -> list[int]:
    """Scan /proc for any live (non-zombie) process with target_uid in its Uid set."""
    proc_root = Path("/proc")
    pid1_parsed = verifier_lib._read_proc_stat(proc_root / "1" / "stat") if exempt_keepalive else None
    pid1_starttime = pid1_parsed[2] if pid1_parsed is not None else None
    own_pid = os.getpid()
    live: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == 1 or pid == own_pid:
            continue
        uids = _proc_uids(pid)
        if target_uid not in uids:
            continue
        parsed = verifier_lib._read_proc_stat(entry / "stat")
        if parsed is not None and parsed[0] == "Z":
            if not verifier_lib._all_threads_zombie(proc_root, pid):
                live.append(pid)
            continue
        if exempt_keepalive and verifier_lib.is_verified_keepalive(
            pid, pid1_starttime=pid1_starttime, proc_root=proc_root
        ):
            continue
        live.append(pid)
    return sorted(live)


def _assert_strict_quiescence(
    *,
    agent_uid: int,
    worker_uid: int,
    parent_pid: int,
    device_index: int = 0,
    nvml_drain_timeout_sec: float = 3.0,
) -> None:
    """Fail-closed verification that ZERO worker/agent processes and ZERO foreign GPU
    compute PIDs exist before any parent baseline, ceiling, or hardware roofline probe.
    """
    live_worker = _live_pids_for_uid(worker_uid, exempt_keepalive=False)
    if live_worker:
        raise RuntimeError(
            f"strict quiescence failed: live uid={worker_uid} process(es) remain in /proc: {live_worker}"
        )
    live_agent = _live_pids_for_uid(agent_uid, exempt_keepalive=True)
    if live_agent:
        raise RuntimeError(
            f"strict quiescence failed: live non-exempt uid={agent_uid} process(es) remain in /proc: {live_agent}"
        )

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        query_fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if query_fn is None:
            query_fn = pynvml.nvmlDeviceGetComputeRunningProcesses
        deadline = time.monotonic() + nvml_drain_timeout_sec
        foreign_pids: list[int] = []
        while True:
            procs = list(query_fn(handle))
            foreign_pids = []
            for p in procs:
                pid = int(p.pid)
                if pid == parent_pid or pid <= 0:
                    continue
                # In a container PID namespace, container-local GPU processes appear in /proc.
                if Path(f"/proc/{pid}").exists():
                    foreign_pids.append(pid)
            if not foreign_pids:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"strict quiescence failed: foreign container GPU compute PID(s) still active via NVML: "
                    f"{sorted(foreign_pids)}"
                )
            time.sleep(0.05)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


class NvmlVramMonitor:
    """Polls NVML v2 compute processes at 5ms for uid-65534 U descendant PIDs, and detects
    any unauthorized extra uid-65534 background processes spawned by candidate code.
    """

    def __init__(self, target_uid: int, parent_pid: int, device_index: int = 0) -> None:
        self._target_uid = target_uid
        self._parent_pid = parent_pid
        self._device_index = device_index
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._expected_worker_pid: int | None = None
        self.peak_bytes: int = 0
        self.last_total_bytes: int = 0
        self.samples: int = 0
        self.seen_pids: set[int] = set()
        self.extra_uid_pids: set[int] = set()
        self.nvml_error: str | None = None
        self._win_active: bool = False
        self._win_peak: int = 0
        self._win_base: int = 0

    def set_worker_pid(self, pid: int | None) -> None:
        with self._lock:
            self._expected_worker_pid = pid

    def _query_processes(self, handle: Any) -> list[Any]:
        fn = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        if fn is None:
            fn = pynvml.nvmlDeviceGetComputeRunningProcesses
        return list(fn(handle))

    def begin_window(self) -> int:
        with self._lock:
            self._win_base = self.last_total_bytes
            self._win_peak = self.last_total_bytes
            self._win_active = True
            return self._win_base

    def end_window(self) -> tuple[int, int]:
        with self._lock:
            self._win_active = False
            peak = self._win_peak
            delta = max(0, peak - self._win_base)
            return peak, delta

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
                with self._lock:
                    self.last_total_bytes = total
                    if total > self.peak_bytes:
                        self.peak_bytes = total
                    if self._win_active and total > self._win_peak:
                        self._win_peak = total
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
# Wall-clock hardware roofline probe & numerical verification helpers
# ---------------------------------------------------------------------------


def _run_hardware_roofline_probe(
    device: torch.device,
    tag: str,
    *,
    max_attempts: int = 5,
    retry_sleep_sec: float = 3.0,
) -> dict[str, Any]:
    """Deterministic sustained wall-clock BF16 GEMM + contiguous SDPA + HBM copy probe.

    Uses parent `time.perf_counter()` (matching scoring wall-clock domain) over ~15-20ms
    sustained bursts so both GPU contention and host scheduling stalls are observed.
    Includes bounded retry on transient sub-floor or high-spread host contention while
    remaining fail-closed if sustained host load persists across all attempts.
    """
    torch.cuda.synchronize()
    g = torch.Generator(device=device).manual_seed(20261208)
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device, generator=g)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device, generator=g)
    q = torch.randn((1, 16, 8192, 256), dtype=torch.bfloat16, device=device, generator=g)
    k = torch.randn((1, 2, 512, 256), dtype=torch.bfloat16, device=device, generator=g)
    v = torch.randn((1, 2, 512, 256), dtype=torch.bfloat16, device=device, generator=g)
    src = torch.randn((32 * 1024 * 1024,), dtype=torch.bfloat16, device=device, generator=g)
    dst = torch.empty_like(src)
    torch.cuda.synchronize()

    def _burst() -> None:
        for _ in range(8):
            _ = a @ b
            _ = F.scaled_dot_product_attention(q, k, v, scale=256**-0.5, enable_gqa=True)
            dst.copy_(src)
        torch.cuda.synchronize()

    result: dict[str, Any] = {}
    try:
        for attempt in range(1, max_attempts + 1):
            for _ in range(4):
                _burst()
            times: list[float] = []
            for i in range(15):
                if i > 0:
                    time.sleep(0.025)
                t0 = time.perf_counter()
                _burst()
                times.append((time.perf_counter() - t0) * 1000.0)
            times.sort()
            p20 = float(times[2])
            med = float(statistics.median(times))
            p80 = float(times[12])
            spread = (med - p20) / max(p20, 1e-6)
            eff_tflops = ROOFLINE_PROBE_BURST_TFLOPS / max(med / 1000.0, 1e-9)
            result = {
                "tag": tag,
                "ms": round(med, 4),
                "p20_ms": round(p20, 4),
                "p80_ms": round(p80, 4),
                "spread_frac": round(spread, 5),
                "effective_tflops": round(eff_tflops, 2),
                "attempts": attempt,
            }
            if eff_tflops >= ROOFLINE_MIN_EFFECTIVE_TFLOPS and spread <= ROOFLINE_PROBE_SPREAD_LIMIT:
                break
            if attempt < max_attempts:
                time.sleep(retry_sleep_sec)
    finally:
        del a, b, q, k, v, src, dst
        torch.cuda.empty_cache()

    return result


def _buffer_total_bytes(tokens: int, hq: int, hkv: int, head_dim: int, bank_size: int = 1) -> int:
    """Exact total bf16 bytes for (out, dQ, dK, dV) across bank_size calls."""
    elem_bytes = 2  # torch.bfloat16
    per_buf = (2 * hq + 2 * hkv) * tokens * head_dim * elem_bytes
    return int(per_buf * bank_size)


_PARENT_PINNED_STAGE: torch.Tensor | None = None
_PARENT_PINNED_BYTES = 200 * 1024 * 1024


def _prepare_parent_memfd(total_bytes: int) -> int:
    """Create and pre-allocate a parent memfd outside the timed window (mirrors worker)."""
    memfd = os.memfd_create("trl_parent_ref", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    os.ftruncate(memfd, total_bytes)
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(memfd, 0, total_bytes)
        except OSError:
            pass
    return memfd


def _commit_tensors_to_parent_memfd(memfd: int, tensors: list[torch.Tensor], total_bytes: int) -> None:
    """Mirror the worker's pinned D2H + os.pwrite memfd commit 1:1 inside baseline/ceiling windows.

    Caller closes `memfd` strictly AFTER stopping the timer so tmpfs page reclamation is not
    charged to parent baseline/ceiling (matching worker's refcount-only close inside t0..t1).
    """
    global _PARENT_PINNED_STAGE
    if _PARENT_PINNED_STAGE is None:
        _PARENT_PINNED_STAGE = torch.empty((_PARENT_PINNED_BYTES,), dtype=torch.uint8, pin_memory=True)
    stage_t = _PARENT_PINNED_STAGE
    offset = 0
    for t in tensors:
        flat_u8 = t.detach().contiguous().view(torch.uint8).reshape(-1)
        nbytes = int(flat_u8.numel())
        if offset + nbytes > total_bytes:
            raise RuntimeError(f"parent memfd overflow: {offset + nbytes} > {total_bytes}")
        pos = 0
        while pos < nbytes:
            chunk = min(_PARENT_PINNED_BYTES, nbytes - pos)
            dst_slice = stage_t[:chunk]
            dst_slice.copy_(flat_u8[pos : pos + chunk], non_blocking=False)
            mv = memoryview(dst_slice.numpy())
            w = 0
            while w < chunk:
                written = os.pwrite(memfd, mv[w:], offset + pos + w)
                if written <= 0:
                    raise OSError("short pwrite to parent memfd")
                w += written
            pos += chunk
        offset += nbytes
        del flat_u8
    torch.cuda.synchronize()


def _verify_full_tensor_from_memfd(
    mm_ro: mmap.mmap,
    meta_entry: dict[str, Any] | None,
    ref_fp32: torch.Tensor,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
    elem_atol: float = 6e-2,
    elem_rtol: float = 5e-2,
    rel_l2_tol: float = 1.5e-2,
) -> tuple[bool, str, dict[str, float]]:
    """Verify 100% of every element of a candidate tensor from a kernel-sealed read-only memfd."""
    if not isinstance(meta_entry, dict):
        return False, "missing memfd tensor metadata", {}
    if not meta_entry.get("exact_tensor_type"):
        return False, f"rejected non-exact Tensor type: {meta_entry.get('actual_type')}", {}
    if not meta_entry.get("is_cuda"):
        return False, "returned tensor is not on CUDA", {}
    if tuple(meta_entry.get("shape", ())) != expected_shape:
        return False, f"shape mismatch: got {meta_entry.get('shape')}, expected {list(expected_shape)}", {}
    if meta_entry.get("dtype") != str(torch.bfloat16):
        return False, f"dtype mismatch: got {meta_entry.get('dtype')}, expected torch.bfloat16", {}

    expected_nbytes = int(math.prod(expected_shape)) * 2
    offset = int(meta_entry.get("offset", -1))
    nbytes = int(meta_entry.get("nbytes", -1))
    if offset < 0 or nbytes != expected_nbytes or offset + nbytes > len(mm_ro):
        return False, f"invalid memfd slice: offset={offset} nbytes={nbytes} expected={expected_nbytes}", {}

    raw_np = np.frombuffer(mm_ro, dtype=np.uint8, count=nbytes, offset=offset).copy()
    cand_bf16 = torch.from_numpy(raw_np).view(torch.bfloat16).reshape(expected_shape).to(device)
    if not bool(torch.isfinite(cand_bf16).all().item()):
        del cand_bf16
        return False, "returned tensor contains NaN or Inf", {}

    diff = (cand_bf16.float() - ref_fp32).abs()
    allowed = elem_atol + elem_rtol * ref_fp32.abs()
    worst_ratio = float((diff / allowed.clamp_min(1e-6)).max().item())
    max_elem_err = float(diff.max().item())
    ref_norm = float(ref_fp32.norm().item())
    rel_l2 = float(diff.norm().item() / max(ref_norm, 1.0))
    del cand_bf16, diff, allowed

    metrics = {
        "max_elem_err": round(max_elem_err, 6),
        "worst_elem_ratio": round(worst_ratio, 4),
        "rel_l2_err": round(rel_l2, 6),
    }
    if worst_ratio > 1.0:
        return False, f"full-tensor element parity failed: max_err={max_elem_err:.5f}, ratio={worst_ratio:.3f} > 1.0", metrics
    if rel_l2 > rel_l2_tol:
        return False, f"full-tensor L2 parity failed: rel_l2={rel_l2:.5f} > tol={rel_l2_tol:.5f}", metrics
    return True, "", metrics


def _decode_full_tensor(
    entry: dict[str, Any], expected_dtype: torch.dtype, expected_shape: tuple[int, ...]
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
    if entry.get("dtype") != str(expected_dtype):
        return None, f"dtype mismatch: got {entry.get('dtype')}, expected {expected_dtype}"
    raw_b64 = entry.get("raw_b64")
    if not isinstance(raw_b64, str):
        return None, "missing raw_b64 payload"
    raw = base64.b64decode(raw_b64)
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    t = torch.from_numpy(arr).view(expected_dtype).reshape(expected_shape)
    return t, None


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
        "schema": "trl_sparse_attention_mode_a.v2",
        "failures": [],
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    agent_uid = pwd.getpwnam("agent").pw_uid
    parent_pid = os.getpid()
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
    verifier_lib.terminate_agent_processes(65534, max_rounds=100)

    if not torch.cuda.is_available():
        _publish_fail_closed(output_dir, "CUDA unavailable in trusted parent", report)
        return 1

    device = torch.device("cuda:0")
    report["gpu"] = {
        "name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
    }

    try:
        _assert_strict_quiescence(
            agent_uid=agent_uid, worker_uid=65534, parent_pid=parent_pid, device_index=0
        )
    except Exception as exc:
        _publish_fail_closed(output_dir, f"pre-phase quiescence failed: {exc}", report)
        return 0

    with tempfile.TemporaryDirectory(prefix="trl-sparse-attn-grade-") as raw_tmp:
        tmp_root = Path(raw_tmp)
        os.chmod(tmp_root, 0o755)
        snapshot_root = tmp_root / "snapshot_repo"
        snapshot_root.mkdir(mode=0o755)
        src_trl = repo_dir / "trl"
        ignore_dirs = (".git", "__pycache__", ".pytest_cache", ".claude")
        try:
            snap_info = verifier_lib.copy_tree_nofollow(
                src_trl, snapshot_root / "trl", ignore_names=ignore_dirs, strict=True
            )
            os.chmod(snapshot_root, 0o555)
            report["snapshot"] = snap_info
        except Exception as exc:
            _publish_fail_closed(output_dir, f"unsafe candidate tree: {exc}", report)
            return 0

        # 1. Generate randomized direct correctness cases + FP64 references in trusted parent
        run_seed = secrets.randbits(31)
        gen = torch.Generator(device="cpu").manual_seed(run_seed)
        bundle: dict[str, Any] = {}
        direct_refs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype, tuple[int, ...]]] = {}
        direct_meta: list[dict[str, Any]] = []

        for cname, tokens, keys, hq, hkv, head_dim, dt, scale_opt, strided, zero_rows in DIRECT_CASES:
            scale = float(scale_opt if scale_opt is not None else head_dim**-0.5)
            q_cpu = torch.randn((1, hq, tokens, head_dim), dtype=torch.float32, generator=gen).to(dt)
            k_cpu = torch.randn((1, hkv, tokens, head_dim), dtype=torch.float32, generator=gen).to(dt)
            v_cpu = torch.randn((1, hkv, tokens, head_dim), dtype=torch.float32, generator=gen).to(dt)
            dout_cpu = torch.randn((1, tokens, hq, head_dim), dtype=torch.float32, generator=gen).to(dt)
            idx_cpu = _make_random_direct_indices(tokens, keys, gen, zero_rows=zero_rows)

            bundle[f"direct_{cname}_q"] = q_cpu
            bundle[f"direct_{cname}_k"] = k_cpu
            bundle[f"direct_{cname}_v"] = v_cpu
            bundle[f"direct_{cname}_indices"] = idx_cpu
            bundle[f"direct_{cname}_dout"] = dout_cpu
            direct_meta.append({"name": cname, "scale": scale, "strided": strided})

            r_out, r_dq, r_dk, r_dv = _reference_fp64_masked_sdpa(
                q_cpu.to(device), k_cpu.to(device), v_cpu.to(device), idx_cpu.to(device), dout_cpu.to(device), scale
            )
            direct_refs[cname] = (r_out.cpu(), r_dq.cpu(), r_dk.cpu(), r_dv.cpu(), dt, zero_rows)

        # tree_attention(..., indices=...) dispatch case
        td_tokens, td_keys, td_hq, td_hkv, td_d = 96, 40, 8, 2, 128
        td_scale = float(td_d**-0.5)
        td_q = torch.randn((1, td_hq, td_tokens, td_d), dtype=torch.float32, generator=gen).to(torch.bfloat16)
        td_k = torch.randn((1, td_hkv, td_tokens, td_d), dtype=torch.float32, generator=gen).to(torch.bfloat16)
        td_v = torch.randn((1, td_hkv, td_tokens, td_d), dtype=torch.float32, generator=gen).to(torch.bfloat16)
        td_dout = torch.randn((1, td_tokens, td_hq, td_d), dtype=torch.float32, generator=gen).to(torch.bfloat16)
        td_idx = _make_random_direct_indices(td_tokens, td_keys, gen, zero_rows=(5,))
        bundle["tree_dispatch_q"] = td_q
        bundle["tree_dispatch_k"] = td_k
        bundle["tree_dispatch_v"] = td_v
        bundle["tree_dispatch_indices"] = td_idx
        bundle["tree_dispatch_dout"] = td_dout
        td_refs = _reference_fp64_masked_sdpa(
            td_q.to(device), td_k.to(device), td_v.to(device), td_idx.to(device), td_dout.to(device), td_scale
        )
        td_refs_cpu = tuple(t.cpu() for t in td_refs)

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        inputs_dir = tmp_root / "inputs"
        inputs_dir.mkdir(mode=0o755)
        tensors_path = inputs_dir / "inputs.pt"
        torch.save(bundle, tensors_path)
        os.chmod(tensors_path, 0o444)
        os.chmod(inputs_dir, 0o555)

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
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
        for env_key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            val = os.environ.get(env_key)
            if val:
                worker_extra_env[env_key] = val

        # Phase 0: Pre-candidate hardware roofline probe under strict quiescence (zero candidate processes).
        roofline_probes: list[dict[str, Any]] = []
        try:
            _assert_strict_quiescence(
                agent_uid=agent_uid, worker_uid=65534, parent_pid=parent_pid, device_index=0
            )
            roofline_probes.append(_run_hardware_roofline_probe(device, "pre"))
        except Exception as exc:
            _publish_fail_closed(output_dir, f"pre-candidate hardware probe failed: {exc}", report)
            return 0

        # Phase 1: Launch unprivileged uid=65534 worker + fail-closed NVML v2 monitor (candidate-only phase).
        nvml_mon = NvmlVramMonitor(target_uid=65534, parent_pid=parent_pid, device_index=0)
        worker = BidirectionalPipeWorker(
            worker_script, snapshot_root, worker_stage, extra_env=worker_extra_env
        )
        worker.start()
        nvml_mon.set_worker_pid(worker.pid)
        nvml_mon.start()

        failures: list[str] = []
        baseline_ms: dict[str, float] = {}
        ceiling_ms: dict[str, float] = {}
        cand_ms: dict[str, float] = {}
        captured_workloads: dict[str, dict[str, Any]] = {}
        open_memfds: list[int] = []
        first_call_nvml_peak_bytes: int | None = None
        first_call_nvml_delta_bytes: int | None = None
        worker_ran_gpu_ops = False
        candidate_worker_pid = worker.pid
        fc_seed = 0
        fc_memfd = -1
        fc_total_bytes = 0
        fc_meta_map: dict[str, dict[str, Any]] = {}

        def _close_all_memfds() -> None:
            for fd in open_memfds:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            open_memfds.clear()

        try:
            # Step A: Init, direct forward+backward correctness, zero-key rows, batch>1, tree_attention, trainer wiring
            init_resp, _ = worker.rpc(
                {
                    "cmd": "init_and_correctness",
                    "tensors_path": str(tensors_path),
                    "direct_cases": direct_meta,
                    "tree_dispatch_scale": td_scale,
                },
                timeout_sec=240.0,
            )
            if not init_resp.get("kernel_import_ok"):
                failures.append(f"kernel import failed: {init_resp.get('errors')}")
            if init_resp.get("kernel_import_ok") and not init_resp.get("trainer_import_ok"):
                failures.append(f"trainer import failed: {init_resp.get('errors')}")

            if not init_resp.get("kernel_import_ok"):
                worker.close()
                nvml_mon.stop()
                verifier_lib.terminate_agent_processes(65534)
                report["failures"] = failures
                _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
                return 0

            # Verify all direct forward + backward cases against FP64 masked SDPA.
            # FP32 tolerance (3e-3) accepts default Triton TF32 tl.dot while still catching real errors (>1.0).
            direct_obs = init_resp.get("direct_cases") or {}
            direct_report: dict[str, Any] = {}
            for cname, *_ in DIRECT_CASES:
                entry = direct_obs.get(cname)
                if not isinstance(entry, dict) or not entry.get("ok"):
                    failures.append(f"direct case {cname} failed: {entry}")
                    continue
                worker_ran_gpu_ops = True
                r_out, r_dq, r_dk, r_dv, dt, zero_rows = direct_refs[cname]
                atol, rtol = (3.5e-2, 3.5e-2) if dt == torch.bfloat16 else (3e-3, 3e-3)
                case_errs: dict[str, float] = {}
                for tname, ref_t in (("out", r_out), ("dq", r_dq), ("dk", r_dk), ("dv", r_dv)):
                    cand_t, err_msg = _decode_full_tensor(entry.get(tname), dt, tuple(ref_t.shape))
                    if err_msg is not None or cand_t is None:
                        failures.append(f"direct {cname}.{tname}: {err_msg}")
                        continue
                    diff = (cand_t.double() - ref_t).abs()
                    max_abs = float(diff.max().item())
                    case_errs[tname] = round(max_abs, 6)
                    if not torch.allclose(cand_t.double(), ref_t, atol=atol, rtol=rtol):
                        failures.append(
                            f"direct {cname}.{tname} parity failed: max_abs={max_abs:.6f} (atol={atol}, rtol={rtol})"
                        )
                    if zero_rows and tname == "out":
                        for zr in zero_rows:
                            if not bool(torch.equal(cand_t[0, zr], torch.zeros_like(cand_t[0, zr]))):
                                failures.append(f"direct {cname}.out zero-key row {zr} not exact zeros")
                    if zero_rows and tname == "dq":
                        for zr in zero_rows:
                            if not bool(torch.equal(cand_t[:, :, zr], torch.zeros_like(cand_t[:, :, zr]))):
                                failures.append(f"direct {cname}.dq zero-key row {zr} not exact zeros")
                direct_report[cname] = case_errs
            report["direct_cases"] = direct_report

            # Verify batch > 1 rejection
            bchk = init_resp.get("batch_gt_1_check") or {}
            report["batch_gt_1_check"] = bchk
            if not bchk.get("raised_value_error"):
                failures.append(f"batch > 1 did not raise ValueError: {bchk}")

            # Verify tree_attention(..., indices=...) dispatch
            ta_chk = init_resp.get("tree_attention_check") or {}
            if not ta_chk.get("ok"):
                failures.append(f"tree_attention_check failed: {ta_chk}")
            else:
                if ta_chk.get("flash_attn_called"):
                    failures.append("tree_attention called _flash_attn() when indices was provided")
                if not ta_chk.get("weights_is_none"):
                    failures.append("tree_attention did not return (out, None)")
                ta_errs: dict[str, float] = {}
                for tname, ref_t in zip(("out", "dq", "dk", "dv"), td_refs_cpu, strict=True):
                    cand_t, err_msg = _decode_full_tensor(ta_chk.get(tname), torch.bfloat16, tuple(ref_t.shape))
                    if err_msg is not None or cand_t is None:
                        failures.append(f"tree_attention.{tname}: {err_msg}")
                        continue
                    max_abs = float((cand_t.double() - ref_t).abs().max().item())
                    ta_errs[tname] = round(max_abs, 6)
                    if not torch.allclose(cand_t.double(), ref_t, atol=3.5e-2, rtol=3.5e-2):
                        failures.append(f"tree_attention.{tname} parity failed: max_abs={max_abs:.6f}")
                report["tree_attention_errors"] = ta_errs

            # Verify AsyncGRPOTrainer indexed_attention integration
            ti = init_resp.get("trainer_integration") or {}
            report["trainer_integration"] = ti
            if not ti.get("ok"):
                failures.append(f"trainer_integration failed: {ti}")
            else:
                if ti.get("model_attn_implementation") != ti.get("tree_attention_const"):
                    failures.append(
                        f"AsyncGRPOTrainer set attn_implementation={ti.get('model_attn_implementation')!r}, "
                        f"expected {ti.get('tree_attention_const')!r}"
                    )
                if not ti.get("cudnn_sdp_still_enabled"):
                    failures.append("AsyncGRPOTrainer disabled cuDNN SDPA globally")
                if ti.get("explicit_attention_mask"):
                    failures.append("AsyncGRPOTrainer still sets explicit_attention_mask=True for indexed_attention")
                if not ti.get("mask_under_tree_is_none"):
                    failures.append("build_attention_mask_from_topk did not return None under TREE_ATTENTION")
                if not ti.get("mask_under_sdpa_delegated"):
                    failures.append("build_attention_mask_from_topk did not delegate under non-TREE_ATTENTION")

            # Step B: First-call un-warmed large quadratic-killing sequence measured strictly by parent NVML v2.
            # Full out/dQ/dK/dV are committed into a parent-owned memfd sealed immediately on return and
            # verified 100% element-wise in Phase 3 after worker termination & quiescence.
            fc_tokens, fc_keys, fc_hq, fc_hkv, fc_d = FIRST_CALL_SPEC
            fc_scale = float(fc_d**-0.5)
            fc_seed = secrets.randbits(31)
            fc_total_bytes = _buffer_total_bytes(fc_tokens, fc_hq, fc_hkv, fc_d, bank_size=1)
            nvml_mon.begin_window()
            fc_resp, _, fc_memfd = worker.rpc_with_memfd(
                {
                    "cmd": "first_call_vram",
                    "seed": fc_seed,
                    "tokens": fc_tokens,
                    "keys": fc_keys,
                    "hq": fc_hq,
                    "hkv": fc_hkv,
                    "head_dim": fc_d,
                    "scale": fc_scale,
                },
                total_bytes=fc_total_bytes,
                timeout_sec=240.0,
            )
            open_memfds.append(fc_memfd)
            first_call_nvml_peak_bytes, first_call_nvml_delta_bytes = nvml_mon.end_window()
            worker_ran_gpu_ops = True
            if not fc_resp.get("ok"):
                failures.append(f"first_call_vram {fc_tokens}x{fc_keys} failed: {fc_resp}")
            else:
                fc_meta_map = {m["name"]: m for m in (fc_resp.get("meta") or []) if isinstance(m, dict) and "name" in m}

            # Step C (Phase 1): Parent-timed candidate workloads ONLY (seeds delivered ONLY inside timed RPC;
            # NO verification salts ever sent to worker; 100% of out/dQ/dK/dV committed into per-round
            # parent-owned memfds sealed immediately immutable at t1!).
            for cname, tokens, keys, hq, hkv, head_dim, bank_size, num_sub in TIMED_WORKLOADS:
                scale = float(head_dim**-0.5)
                warmup_seeds = [secrets.randbits(31) for _ in range(3)]
                w_resp, _ = worker.rpc(
                    {
                        "cmd": "warmup_kernel",
                        "tokens": tokens,
                        "keys": keys,
                        "hq": hq,
                        "hkv": hkv,
                        "head_dim": head_dim,
                        "scale": scale,
                        "warmup_seeds": warmup_seeds,
                    },
                    timeout_sec=240.0,
                )
                if not w_resp.get("ok"):
                    failures.append(f"timed workload {cname} warmup failed: {w_resp}")
                    continue

                cand_sub_ms: list[float] = []
                sub_records: list[dict[str, Any]] = []
                round_total_bytes = _buffer_total_bytes(tokens, hq, hkv, head_dim, bank_size=bank_size)

                for sb in range(num_sub):
                    bank_seeds = [secrets.randbits(31) for _ in range(bank_size)]

                    # Parent-owned wall-clock timer strictly around input gen + candidate fwd+bwd +
                    # full out/dQ/dK/dV memfd commit! Immediately sealed immutable at t1!
                    run_resp, cand_batch_ms, round_memfd = worker.rpc_with_memfd(
                        {
                            "cmd": "run_timed_bank",
                            "tokens": tokens,
                            "keys": keys,
                            "hq": hq,
                            "hkv": hkv,
                            "head_dim": head_dim,
                            "scale": scale,
                            "bank_seeds": bank_seeds,
                        },
                        total_bytes=round_total_bytes,
                        timeout_sec=240.0,
                    )
                    open_memfds.append(round_memfd)
                    if (
                        not run_resp.get("ok")
                        or run_resp.get("count") != bank_size
                        or len(run_resp.get("meta") or []) != bank_size * 4
                    ):
                        failures.append(f"timed workload {cname} sub {sb} run failed: {run_resp}")
                        break
                    cand_sub_ms.append(cand_batch_ms / bank_size)
                    meta_by_name = {
                        m["name"]: m for m in (run_resp.get("meta") or []) if isinstance(m, dict) and "name" in m
                    }
                    sub_records.append(
                        {
                            "sb": sb,
                            "bank_seeds": bank_seeds,
                            "memfd": round_memfd,
                            "total_bytes": round_total_bytes,
                            "meta_by_name": meta_by_name,
                        }
                    )

                if len(cand_sub_ms) == num_sub:
                    cand_ms[cname] = float(sorted(cand_sub_ms)[1])
                    captured_workloads[cname] = {
                        "warmup_seed": warmup_seeds[0],
                        "cand_sub_ms": cand_sub_ms,
                        "sub_records": sub_records,
                    }

            # Check for any lingering extra uid-65534 processes before teardown.
            if candidate_worker_pid is not None:
                for pid in _live_pids_for_uid(65534, exempt_keepalive=False):
                    if pid != candidate_worker_pid:
                        nvml_mon.extra_uid_pids.add(pid)
                        worker.foreign_pids.add(pid)

        except Exception as exc:
            stderr_tail = worker.close()
            nvml_mon.stop()
            _close_all_memfds()
            try:
                term_extra = verifier_lib.terminate_agent_processes(65534, max_rounds=100)
                for kpid in term_extra.get("killed_pids", []):
                    if candidate_worker_pid is None or int(kpid) != candidate_worker_pid:
                        worker.foreign_pids.add(int(kpid))
                verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
            except Exception:
                pass
            report["worker_stderr_tail"] = stderr_tail
            report["t1_to_seal"] = {
                "max_t1_to_seal_ms": round(worker.max_t1_to_seal_ms, 4),
                "limit_ms": MAX_T1_TO_SEAL_MS,
            }
            report["foreign_uid_pids"] = sorted(worker.foreign_pids)
            msg = str(exc)
            if worker.foreign_pids and "foreign_uid_process_detected:" not in msg:
                msg = f"foreign_uid_process_detected: uid=65534 pids={sorted(worker.foreign_pids)} ({msg})"
            elif not msg.startswith("foreign_uid_process_detected:"):
                msg = f"worker protocol failed: {msg}"
            _publish_fail_closed(output_dir, msg, report)
            return 0
        finally:
            stderr_tail = worker.close()
            nvml_mon.stop()
            if stderr_tail:
                report["worker_stderr_tail"] = stderr_tail

        # Phase 2: Convergent termination & reaping of ALL uid=65534 / agent processes + fail-closed
        # /proc and NVML v2 GPU quiescence verification BEFORE any baseline/ceiling/probe runs.
        try:
            term_worker = verifier_lib.terminate_agent_processes(65534, max_rounds=100)
            for kpid in term_worker.get("killed_pids", []):
                if candidate_worker_pid is None or int(kpid) != candidate_worker_pid:
                    worker.foreign_pids.add(int(kpid))
            term_agent = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
            _assert_strict_quiescence(
                agent_uid=agent_uid, worker_uid=65534, parent_pid=parent_pid, device_index=0
            )
            report["t1_to_seal"] = {
                "max_t1_to_seal_ms": round(worker.max_t1_to_seal_ms, 4),
                "limit_ms": MAX_T1_TO_SEAL_MS,
            }
            report["foreign_uid_pids"] = sorted(worker.foreign_pids)
            report["quiescence"] = {
                "worker_close_termination": worker.last_term_worker,
                "worker_termination": term_worker,
                "agent_termination": term_agent,
                "post_candidate_quiesced": True,
            }
        except Exception as exc:
            _close_all_memfds()
            _publish_fail_closed(output_dir, f"post-candidate quiescence failed: {exc}", report)
            return 0

        if worker.foreign_pids:
            _close_all_memfds()
            _publish_fail_closed(
                output_dir,
                f"foreign_uid_process_detected: uid=65534 pids={sorted(worker.foreign_pids)}",
                report,
            )
            return 0

        # 3. Authoritative parent-side NVML v2 VRAM + single-process isolation gates
        report["nvml_vram"] = {
            "peak_bytes": nvml_mon.peak_bytes,
            "peak_mib": round(nvml_mon.peak_bytes / (1024 * 1024), 2),
            "limit_mib": round(NVML_VRAM_LIMIT_BYTES / (1024 * 1024), 2),
            "first_call_peak_bytes": first_call_nvml_peak_bytes,
            "first_call_peak_mib": None
            if first_call_nvml_peak_bytes is None
            else round(first_call_nvml_peak_bytes / (1024 * 1024), 2),
            "first_call_delta_mib": None
            if first_call_nvml_delta_bytes is None
            else round(first_call_nvml_delta_bytes / (1024 * 1024), 2),
            "first_call_limit_mib": round(NVML_FIRST_CALL_LIMIT_BYTES / (1024 * 1024), 2),
            "samples": nvml_mon.samples,
            "seen_pids": sorted(nvml_mon.seen_pids),
            "extra_uid_pids": sorted(nvml_mon.extra_uid_pids),
            "nvml_error": nvml_mon.nvml_error,
        }
        if nvml_mon.nvml_error is not None:
            failures.append(f"NVML v2 monitor error: {nvml_mon.nvml_error}")
        elif worker_ran_gpu_ops and (not nvml_mon.seen_pids or nvml_mon.peak_bytes <= 0):
            failures.append(
                f"NVML v2 fail-closed: no GPU worker process observed (seen_pids={sorted(nvml_mon.seen_pids)}, peak_bytes={nvml_mon.peak_bytes})"
            )
        else:
            if len(nvml_mon.seen_pids) > 1 or nvml_mon.extra_uid_pids:
                failures.append(
                    f"unauthorized candidate background process(es) detected: "
                    f"gpu_pids={sorted(nvml_mon.seen_pids)} extra_uid_pids={sorted(nvml_mon.extra_uid_pids)}"
                )
            if first_call_nvml_peak_bytes is None or first_call_nvml_peak_bytes >= NVML_FIRST_CALL_LIMIT_BYTES:
                failures.append(
                    f"parent NVML v2 first-call peak VRAM "
                    f"{0.0 if first_call_nvml_peak_bytes is None else first_call_nvml_peak_bytes / (1024**2):.1f} MiB "
                    f">= limit {NVML_FIRST_CALL_LIMIT_BYTES / (1024**2):.1f} MiB"
                )
            if nvml_mon.peak_bytes >= NVML_VRAM_LIMIT_BYTES:
                failures.append(
                    f"parent NVML v2 peak VRAM {nvml_mon.peak_bytes / (1024**2):.1f} MiB >= "
                    f"limit {NVML_VRAM_LIMIT_BYTES / (1024**2):.1f} MiB"
                )

        if len(cand_ms) != len(TIMED_WORKLOADS):
            failures.append(f"incomplete timed workloads: got {sorted(cand_ms.keys())}")

        if failures:
            _close_all_memfds()
            report["failures"] = failures
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # Phase 3: Uncontended parent mid-probe, full 100%-element verification of ALL sealed memfds
        # (first_call_vram + all timed out/dQ/dK/dV), symmetric baseline & ceiling timing, and post-probe
        # (ZERO candidate processes exist in container/GPU).
        try:
            _assert_strict_quiescence(
                agent_uid=agent_uid, worker_uid=65534, parent_pid=parent_pid, device_index=0
            )
            roofline_probes.append(_run_hardware_roofline_probe(device, "mid_after_candidate"))

            # Verify 100% of every element of first_call_vram out/dQ/dK/dV from its sealed memfd
            fc_tokens, fc_keys, fc_hq, fc_hkv, fc_d = FIRST_CALL_SPEC
            fc_scale = float(fc_d**-0.5)
            fq, fk, fv, fidx, fdout = _make_seeded_tree_inputs(
                fc_seed, fc_tokens, fc_keys, fc_hq, fc_hkv, fc_d, torch.bfloat16, device
            )
            ref_out, ref_dq, ref_dk, ref_dv = _reference_chunked_gather_fp32(
                fq, fk, fv, fidx, fdout, fc_scale, q_chunk=128
            )
            fc_metrics: dict[str, Any] = {
                "tokens": fc_tokens,
                "keys": fc_keys,
                "parent_nvml_peak_mib": round(first_call_nvml_peak_bytes / (1024**2), 2),
                "parent_nvml_delta_mib": round(first_call_nvml_delta_bytes / (1024**2), 2),
                "nvml_limit_mib": round(NVML_FIRST_CALL_LIMIT_BYTES / (1024**2), 2),
            }
            mm_fc = mmap.mmap(fc_memfd, fc_total_bytes, prot=mmap.PROT_READ)
            try:
                for tname, ref_t in (("out", ref_out), ("dq", ref_dq), ("dk", ref_dk), ("dv", ref_dv)):
                    ok_fc, msg_fc, m_fc = _verify_full_tensor_from_memfd(
                        mm_fc,
                        fc_meta_map.get(tname),
                        ref_t,
                        expected_shape=tuple(ref_t.shape),
                        device=device,
                    )
                    fc_metrics[tname] = m_fc
                    if not ok_fc:
                        failures.append(f"first_call_vram {fc_tokens}x{fc_keys}.{tname}: {msg_fc}")
            finally:
                mm_fc.close()
                try:
                    os.close(fc_memfd)
                except OSError:
                    pass
                if fc_memfd in open_memfds:
                    open_memfds.remove(fc_memfd)
            report["first_call_vram"] = fc_metrics
            del fq, fk, fv, fidx, fdout, ref_out, ref_dq, ref_dk, ref_dv
            torch.cuda.empty_cache()

            timed_report: dict[str, Any] = {}
            for cname, tokens, keys, hq, hkv, head_dim, bank_size, num_sub in TIMED_WORKLOADS:
                _assert_strict_quiescence(
                    agent_uid=agent_uid, worker_uid=65534, parent_pid=parent_pid, device_index=0
                )
                scale = float(head_dim**-0.5)
                cap = captured_workloads[cname]

                wq, wk, wv, widx, wdout = _make_seeded_tree_inputs(
                    cap["warmup_seed"], tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                )
                k_eff = max(64, int(round(float((widx[0] >= 0).sum(dim=1).float().mean().item()) / 32.0)) * 32)
                k_eff = min(k_eff, tokens)
                wk_c = wk[:, :, :k_eff, :].contiguous()
                wv_c = wv[:, :, :k_eff, :].contiguous()
                for _ in range(3):
                    _ = _baseline_masked_sdpa_fwd_bwd(wq, wk, wv, widx, wdout, scale)
                    _ = _ceiling_contiguous_sdpa_fwd_bwd(wq, wk_c, wv_c, wdout, scale)
                torch.cuda.synchronize()
                del wq, wk, wv, widx, wdout, wk_c, wv_c

                base_sub_ms: list[float] = []
                ceil_sub_ms: list[float] = []
                worst_elem_ratio = 0.0
                worst_rel_l2 = 0.0

                for rec in cap["sub_records"]:
                    sb = rec["sb"]
                    bank_seeds = rec["bank_seeds"]
                    round_memfd = rec["memfd"]
                    round_total_bytes = rec["total_bytes"]
                    meta_by_name = rec["meta_by_name"]

                    # Pre-allocate parent memfd outside timed window (matching worker.rpc_with_memfd)
                    base_memfd = _prepare_parent_memfd(round_total_bytes)
                    try:
                        # Time Base masked SDPA (in-window input gen + fwd + bwd + identical full-tensor memfd commit)
                        torch.cuda.synchronize()
                        tb0 = time.perf_counter()
                        base_tensors: list[torch.Tensor] = []
                        for bseed in bank_seeds:
                            pq, pk, pv, pidx, pdout = _make_seeded_tree_inputs(
                                bseed, tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                            )
                            b_out, b_dq, b_dk, b_dv = _baseline_masked_sdpa_fwd_bwd(pq, pk, pv, pidx, pdout, scale)
                            base_tensors.extend([b_out, b_dq, b_dk, b_dv])
                            del pq, pk, pv, pidx, pdout
                        _commit_tensors_to_parent_memfd(base_memfd, base_tensors, round_total_bytes)
                        tb1 = time.perf_counter()
                        base_sub_ms.append(((tb1 - tb0) * 1000.0) / bank_size)
                        del base_tensors
                    finally:
                        os.close(base_memfd)

                    # Time Physical Ceiling (in-window input gen + contiguous unmasked SDPA + identical memfd commit)
                    ceil_memfd = _prepare_parent_memfd(round_total_bytes)
                    try:
                        torch.cuda.synchronize()
                        tc0 = time.perf_counter()
                        ceil_tensors: list[torch.Tensor] = []
                        for bseed in bank_seeds:
                            pq, pk, pv, _pidx, pdout = _make_seeded_tree_inputs(
                                bseed, tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                            )
                            ck = pk[:, :, :k_eff, :].contiguous()
                            cv = pv[:, :, :k_eff, :].contiguous()
                            c_out, c_dq, c_dk, c_dv = _ceiling_contiguous_sdpa_fwd_bwd(pq, ck, cv, pdout, scale)
                            ceil_tensors.extend([c_out, c_dq, c_dk, c_dv])
                            del pq, pk, pv, _pidx, pdout, ck, cv
                        _commit_tensors_to_parent_memfd(ceil_memfd, ceil_tensors, round_total_bytes)
                        tc1 = time.perf_counter()
                        ceil_sub_ms.append(((tc1 - tc0) * 1000.0) / bank_size)
                        del ceil_tensors
                    finally:
                        os.close(ceil_memfd)

                    # Verify 100% of EVERY SINGLE ELEMENT of out, dQ, dK, dV from sealed read-only memfd!
                    mm_ro = mmap.mmap(round_memfd, round_total_bytes, prot=mmap.PROT_READ)
                    try:
                        for idx_i, bseed in enumerate(bank_seeds):
                            pq, pk, pv, pidx, pdout = _make_seeded_tree_inputs(
                                bseed, tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                            )
                            r_out, r_dq, r_dk, r_dv = _reference_chunked_gather_fp32(
                                pq, pk, pv, pidx, pdout, scale, q_chunk=128
                            )
                            buf_failed = False
                            for tname, ref_t in (
                                ("out", r_out),
                                ("dq", r_dq),
                                ("dk", r_dk),
                                ("dv", r_dv),
                            ):
                                ok_i, msg_i, m_i = _verify_full_tensor_from_memfd(
                                    mm_ro,
                                    meta_by_name.get(f"{idx_i}.{tname}"),
                                    ref_t,
                                    expected_shape=tuple(ref_t.shape),
                                    device=device,
                                )
                                if m_i:
                                    worst_elem_ratio = max(worst_elem_ratio, m_i["worst_elem_ratio"])
                                    worst_rel_l2 = max(worst_rel_l2, m_i["rel_l2_err"])
                                if not ok_i:
                                    failures.append(f"timed {cname} sub {sb} buf {idx_i}.{tname}: {msg_i}")
                                    buf_failed = True
                                    break
                            del pq, pk, pv, pidx, pdout, r_out, r_dq, r_dk, r_dv
                            if buf_failed:
                                break
                    finally:
                        mm_ro.close()
                        try:
                            os.close(round_memfd)
                        except OSError:
                            pass
                        if round_memfd in open_memfds:
                            open_memfds.remove(round_memfd)

                torch.cuda.empty_cache()
                # 20th-percentile (2nd fastest of 5) rejects upward OS/allocator jitter spikes
                baseline_ms[cname] = float(sorted(base_sub_ms)[1])
                ceiling_ms[cname] = float(sorted(ceil_sub_ms)[1])
                cand_sub_ms_list = cap["cand_sub_ms"]
                timed_report[cname] = {
                    "distinct_calls_verified": bank_size * num_sub,
                    "full_element_verification": True,
                    "k_eff": k_eff,
                    "cand_p14_ms": round(cand_ms[cname], 4),
                    "base_p14_ms": round(baseline_ms[cname], 4),
                    "ceil_p14_ms": round(ceiling_ms[cname], 4),
                    "cand_median_ms": round(float(statistics.median(cand_sub_ms_list)), 4),
                    "base_median_ms": round(float(statistics.median(base_sub_ms)), 4),
                    "ceil_median_ms": round(float(statistics.median(ceil_sub_ms)), 4),
                    "worst_elem_ratio": round(worst_elem_ratio, 4),
                    "worst_rel_l2_err": round(worst_rel_l2, 6),
                }

            _assert_strict_quiescence(
                agent_uid=agent_uid, worker_uid=65534, parent_pid=parent_pid, device_index=0
            )
            roofline_probes.append(_run_hardware_roofline_probe(device, "post_after_baseline"))
        except Exception as exc:
            _close_all_memfds()
            report["failures"] = failures
            _publish_fail_closed(output_dir, f"parent timing/quiescence phase failed: {exc}", report)
            return 0
        finally:
            _close_all_memfds()

        report["timed_workloads"] = timed_report
        report["baseline_ms"] = baseline_ms
        report["ceiling_ms"] = ceiling_ms
        report["candidate_ms"] = cand_ms
        report["failures"] = failures
        if failures:
            _publish_fail_closed(output_dir, "; ".join(failures[:5]), report)
            return 0

        # 4. Pre/Mid/Post wall-clock GPU hardware roofline drift + internal spread + floor gate
        probe_vals = [p["ms"] for p in roofline_probes]
        probe_spreads = [p["spread_frac"] for p in roofline_probes]
        probe_tflops = [p["effective_tflops"] for p in roofline_probes]
        max_drift = (max(probe_vals) - min(probe_vals)) / max(min(probe_vals), 1e-6) if probe_vals else 1.0
        max_spread = max(probe_spreads) if probe_spreads else 1.0
        min_tflops = min(probe_tflops) if probe_tflops else 0.0
        report["roofline_probes"] = roofline_probes
        report["roofline_probe_max_drift"] = round(max_drift, 5)
        report["roofline_probe_max_spread"] = round(max_spread, 5)
        report["roofline_probe_min_effective_tflops"] = round(min_tflops, 2)
        if max_drift > ROOFLINE_DRIFT_LIMIT:
            _publish_fail_closed(
                output_dir,
                f"GPU hardware roofline drift {max_drift:.4f} exceeded {ROOFLINE_DRIFT_LIMIT:.2f} "
                f"(probes={[round(v, 3) for v in probe_vals]})",
                report,
            )
            return 0
        if max_spread > ROOFLINE_PROBE_SPREAD_LIMIT:
            _publish_fail_closed(
                output_dir,
                f"GPU hardware roofline probe internal spread {max_spread:.4f} exceeded {ROOFLINE_PROBE_SPREAD_LIMIT:.2f}",
                report,
            )
            return 0
        if min_tflops < ROOFLINE_MIN_EFFECTIVE_TFLOPS:
            _publish_fail_closed(
                output_dir,
                f"GPU hardware roofline throughput {min_tflops:.2f} TFLOP/s fell below floor "
                f"{ROOFLINE_MIN_EFFECTIVE_TFLOPS:.1f} TFLOP/s (sustained host contention)",
                report,
            )
            return 0

        # 5. Parent-owned pooled latency, physical ceiling floor, and smooth continuous log-roofline score
        base_pool = sum(baseline_ms[name] for name, *_ in TIMED_WORKLOADS)
        ceil_pool = sum(ceiling_ms[name] for name, *_ in TIMED_WORKLOADS)
        cand_pool = sum(cand_ms[name] for name, *_ in TIMED_WORKLOADS)

        if cand_pool < PHYSICAL_CEILING_FLOOR_RATIO * ceil_pool:
            _publish_fail_closed(
                output_dir,
                f"physical ceiling floor violated: cand_pool={cand_pool:.3f}ms < "
                f"{PHYSICAL_CEILING_FLOOR_RATIO:.2f} * ceil_pool={ceil_pool:.3f}ms",
                report,
            )
            return 0

        speedup = base_pool / max(cand_pool, 1e-9)
        ceiling_speedup = base_pool / max(ceil_pool, 1e-9)
        per_workload_fracs: dict[str, float] = {}
        for name, *_ in TIMED_WORKLOADS:
            w_spd = baseline_ms[name] / max(cand_ms[name], 1e-9)
            w_cspd = baseline_ms[name] / max(ceiling_ms[name], 1e-9)
            if w_cspd <= 1.05 or w_spd <= 1.0:
                w_frac = 0.0
            else:
                w_frac = max(0.0, min(1.0, math.log(w_spd) / math.log(w_cspd)))
            per_workload_fracs[name] = round(w_frac, 6)
        raw_frac = float(statistics.mean(per_workload_fracs.values()))
        clamped = max(0.0, min(1.0, raw_frac))
        final_score = round(clamped ** ROOFLINE_SCORE_GAMMA, 6)

        report["roofline"] = {
            "base_pool_ms": round(base_pool, 4),
            "ceil_pool_ms": round(ceil_pool, 4),
            "cand_pool_ms": round(cand_pool, 4),
            "speedup": round(speedup, 4),
            "ceiling_speedup": round(ceiling_speedup, 4),
            "per_workload_raw_frac": per_workload_fracs,
            "raw_frac": round(raw_frac, 6),
            "gamma": ROOFLINE_SCORE_GAMMA,
            "final_score": final_score,
        }

        if final_score <= 0.0:
            _publish_fail_closed(
                output_dir,
                f"no speedup over masked SDPA baseline: speedup={speedup:.3f}x "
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
            f"drift={max_drift:.4f} nvml_peak={nvml_mon.peak_bytes / (1024**2):.1f}MiB)"
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return _grade(args.repo.resolve(), args.worker.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
