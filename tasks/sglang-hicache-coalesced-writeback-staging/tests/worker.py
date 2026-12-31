#!/usr/bin/env python3
"""Observation-only unprivileged GPU worker for sglang-hicache-coalesced-writeback-staging.

Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`
against a root-owned read-only snapshot of candidate `/workspace/sglang/python`,
communicating synchronously with the trusted root parent over dedicated
bidirectional O_CLOEXEC pipes and a parent-owned `memfd` host KV pool.

Security model:
- ZERO secrets (`canary_seed`, `sample_seed`, `salt`, `sample_specs`) and ZERO
  digest calculations live in this worker process.
- All host KV pool backing buffers are allocated zero-copy inside the parent-owned
  `memfd` (pinned once via `cudaHostRegister` prior to candidate import). The
  trusted root parent directly stamps canaries/poisons into the `memfd` and
  directly reads and hashes raw host bytes immediately after each write-back ACK.
- Zero nested closure cells exist in `_serve`, `sys.modules["__main__"].__dict__`
  is cleared before importing candidate code, active-stream synchronization uses
  pre-bound immutable C/ctypes primitives, and round inputs are deleted from
  `_serve` locals before invoking candidate code in a minimal leaf call frame.
"""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

# Pre-bind C-level CUDA / OS / framing / tensor primitives BEFORE importing candidate code.
_ORIG_C_CUDA_SYNC = torch._C._cuda_synchronize
_ORIG_C_GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
_ORIG_RESET_PEAK_MEM = torch.cuda.reset_peak_memory_stats
_ORIG_MAX_MEM_ALLOC = torch.cuda.max_memory_allocated
_ORIG_MEM_ALLOC = torch.cuda.memory_allocated
_ORIG_EMPTY_CACHE = torch.cuda.empty_cache
_ORIG_IS_CUDA_AVAILABLE = torch.cuda.is_available

_ORIG_ARANGE = torch.arange
_ORIG_TENSOR = torch.tensor
_ORIG_ZEROS = torch.zeros
_ORIG_FROM_NUMPY = torch.from_numpy

_ORIG_T_VIEW = torch.Tensor.view
_ORIG_T_COPY_ = torch.Tensor.copy_
_ORIG_T_ZERO_ = torch.Tensor.zero_

_ORIG_OS_READ = os.read
_ORIG_OS_WRITE = os.write
_ORIG_OS_GETPID = os.getpid
_ORIG_JSON_DUMPS = json.dumps
_ORIG_JSON_LOADS = json.loads
_ORIG_SLEEP = time.sleep
_ORIG_TIME_PERF_COUNTER = time.perf_counter
_ORIG_TIME_MONOTONIC = time.monotonic
_ORIG_TIME_TIME = time.time
_ORIG_EVENT_ELAPSED_TIME = torch.cuda.Event.elapsed_time
_ORIG_GC_COLLECT = gc.collect

_HDR_STRUCT = struct.Struct(">Q")
_HDR_PACK = _HDR_STRUCT.pack
_HDR_UNPACK = _HDR_STRUCT.unpack
_HDR_SIZE = _HDR_STRUCT.size
_MAX_CMD_BYTES = 32 * 1024 * 1024


def _load_libcudart() -> ctypes.CDLL:
    for lib_name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            return ctypes.CDLL(lib_name)
        except OSError:
            continue
    nv_spec = importlib.util.find_spec("nvidia")
    if nv_spec and nv_spec.submodule_search_locations:
        for loc in nv_spec.submodule_search_locations:
            for p in Path(loc).rglob("libcudart.so*"):
                if p.is_file():
                    try:
                        return ctypes.CDLL(str(p))
                    except OSError:
                        continue
    raise RuntimeError("failed to load libcudart for memfd host registration")


class _ShmAllocator:
    """Bump allocator carving aligned views from a single CUDA-registered memfd."""

    __slots__ = ("_u8", "_total", "_cursor", "_view")

    def __init__(self, u8: torch.Tensor, total: int, view_fn: Any) -> None:
        self._u8 = u8
        self._total = int(total)
        self._cursor = 0
        self._view = view_fn

    def reset(self) -> None:
        self._cursor = 0

    def reserve_bytes(self, nbytes: int, align: int = 4096) -> int:
        off = (self._cursor + align - 1) & ~(align - 1)
        if off + nbytes > self._total:
            raise RuntimeError(
                f"memfd host pool exhausted: need {off + nbytes} bytes > {self._total}"
            )
        self._cursor = off + nbytes
        return off

    def alloc(
        self,
        dims: tuple[int, ...],
        dtype: torch.dtype,
        device: str = "cpu",
        pin_memory: bool = True,
        allocator: Any = None,
        registration_granularity_bytes: int | None = None,
    ) -> torch.Tensor:
        del device, pin_memory, allocator, registration_granularity_bytes
        numel = 1
        shape = tuple(int(d) for d in dims)
        for d in shape:
            numel *= d
        nbytes = numel * int(dtype.itemsize)
        off = self.reserve_bytes(nbytes)
        raw = self._u8[off : off + nbytes]
        return self._view(self._view(raw, dtype), shape)


def _invoke_backup(
    backup_fn: Any,
    dev_pool: Any,
    host_indices: torch.Tensor,
    dev_indices: torch.Tensor,
) -> None:
    """Minimal leaf call frame exposing zero harness locals to candidate stack inspection."""
    backup_fn(dev_pool, host_indices, dev_indices, "kernel")


def _invoke_load_layer(
    load_fn: Any,
    dev_pool: Any,
    host_idx_gpu: torch.Tensor,
    dev_idx_i64: torch.Tensor,
    layer_id: int,
) -> None:
    """Minimal leaf call frame for load_to_device_per_layer."""
    load_fn(dev_pool, host_idx_gpu, dev_idx_i64, layer_id, "kernel")


def _build_page_mapping(
    order_mode: str,
    num_pages: int,
    pool_pages: int,
    host_pool_pages: int,
    map_seed: int,
    num_gaps: int,
    np_mod: Any,
) -> tuple[Any, Any]:
    """Deterministically build (device_pages, host_pages) matching grade.py."""
    rng = np_mod.random.default_rng(int(map_seed) & 0xFFFFFFFFFFFFFFFF)
    dev_pages = rng.permutation(pool_pages)[:num_pages].astype(np_mod.int64)

    if order_mode == "ascending":
        max_lead = max(1, min(16, host_pool_pages - num_pages - 2))
        lead = int(rng.integers(1, max_lead + 1))
        host_pages = np_mod.arange(lead, lead + num_pages, dtype=np_mod.int64)
    elif order_mode == "descending":
        max_lead = max(1, min(16, host_pool_pages - num_pages - 2))
        lead = int(rng.integers(1, max_lead + 1))
        host_pages = np_mod.arange(lead + num_pages - 1, lead - 1, -1, dtype=np_mod.int64)
    elif order_mode == "gapped":
        gaps = max(1, int(num_gaps))
        if gaps >= num_pages:
            gaps = max(1, num_pages // 2)
        cuts = sorted(rng.choice(np_mod.arange(1, num_pages), size=gaps, replace=False).tolist())
        lead = int(rng.integers(1, max(2, min(8, host_pool_pages - num_pages - gaps - 2))))
        host_list: list[int] = []
        cur_host = lead
        prev_cut = 0
        for cut in cuts:
            run_len = cut - prev_cut
            host_list.extend(range(cur_host, cur_host + run_len))
            cur_host += run_len + 1
            prev_cut = cut
        tail_len = num_pages - prev_cut
        host_list.extend(range(cur_host, cur_host + tail_len))
        host_pages = np_mod.asarray(host_list, dtype=np_mod.int64)
    elif order_mode == "permuted":
        avail = np_mod.arange(1, host_pool_pages - 1, dtype=np_mod.int64)
        host_pages = rng.choice(avail, size=num_pages, replace=False).astype(np_mod.int64)
    else:
        raise ValueError(f"unknown order_mode: {order_mode!r}")

    return dev_pages, host_pages


def _token_indices_from_pages(
    pages_np: Any,
    page_size: int,
    device: Any,
    dtype: Any,
    tensor_fn: Any,
    np_mod: Any,
    i32_dtype: Any,
    i64_dtype: Any,
) -> Any:
    if page_size == 1:
        toks_np = pages_np.astype(np_mod.int64, copy=False)
    else:
        offsets = np_mod.arange(page_size, dtype=np_mod.int64)[None, :]
        toks_np = (pages_np.astype(np_mod.int64)[:, None] * page_size + offsets).reshape(-1)
    if dtype == i32_dtype:
        return tensor_fn(toks_np.astype(np_mod.int32, copy=False), dtype=i32_dtype, device=device)
    return tensor_fn(toks_np, dtype=i64_dtype, device=device)


def _tensor_shm_descriptor(t: torch.Tensor, shm_base: int, shm_bytes: int) -> dict[str, Any]:
    ptr = int(t.data_ptr())
    shape = [int(s) for s in t.shape]
    strides = [int(s) for s in t.stride()]
    itemsize = int(t.element_size())
    if any(s <= 0 for s in shape):
        span_nbytes = 0
    else:
        max_elem = sum((s - 1) * st for s, st in zip(shape, strides))
        span_nbytes = (max_elem + 1) * itemsize
    offset = ptr - shm_base
    if offset < 0 or offset + span_nbytes > shm_bytes:
        raise RuntimeError(
            f"host KV buffer is outside parent memfd (offset={offset}, span_nbytes={span_nbytes}, limit={shm_bytes})"
        )
    return {
        "offset": offset,
        "nbytes": span_nbytes,
        "shape": shape,
        "strides": strides,
        "itemsize": itemsize,
        "is_contiguous": bool(t.is_contiguous()),
    }


def _serve(cmd_fd: int, obs_fd: int, shm_fd: int, shm_bytes: int) -> int:
    # Bind every C/ctypes/builtin/module primitive strictly as local variables (ZERO closure cells!).
    np_mod = np
    torch_mod = torch
    time_mod = time
    traceback_mod = traceback
    simple_ns = SimpleNamespace
    orig_perf_counter = _ORIG_TIME_PERF_COUNTER
    orig_monotonic = _ORIG_TIME_MONOTONIC
    orig_time_fn = _ORIG_TIME_TIME
    orig_event_elapsed = _ORIG_EVENT_ELAPSED_TIME
    t_int16 = torch.int16
    t_int32 = torch.int32
    t_int64 = torch.int64
    t_bf16 = torch.bfloat16
    t_device = torch.device
    c_size_t = ctypes.c_size_t
    c_uint = ctypes.c_uint
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int

    os_read = _ORIG_OS_READ
    os_write = _ORIG_OS_WRITE
    os_getpid = _ORIG_OS_GETPID
    json_dumps = _ORIG_JSON_DUMPS
    json_loads = _ORIG_JSON_LOADS
    hdr_pack = _HDR_PACK
    hdr_unpack = _HDR_UNPACK
    hdr_size = _HDR_SIZE
    max_cmd_bytes = _MAX_CMD_BYTES

    c_cuda_sync = _ORIG_C_CUDA_SYNC
    c_get_raw_stream = _ORIG_C_GET_RAW_STREAM
    reset_peak_mem = _ORIG_RESET_PEAK_MEM
    max_mem_alloc = _ORIG_MAX_MEM_ALLOC
    mem_alloc = _ORIG_MEM_ALLOC
    empty_cache = _ORIG_EMPTY_CACHE
    is_cuda_available = _ORIG_IS_CUDA_AVAILABLE
    arange_fn = _ORIG_ARANGE
    tensor_fn = _ORIG_TENSOR
    zeros_fn = _ORIG_ZEROS
    from_numpy_fn = _ORIG_FROM_NUMPY
    view_fn = _ORIG_T_VIEW
    copy_fn = _ORIG_T_COPY_
    zero_fn = _ORIG_T_ZERO_
    sleep_fn = _ORIG_SLEEP
    gc_collect = _ORIG_GC_COLLECT

    invoke_backup = _invoke_backup
    invoke_load_layer = _invoke_load_layer
    build_map = _build_page_mapping
    tok_idx_fn = _token_indices_from_pages
    desc_fn = _tensor_shm_descriptor
    shm_alloc_cls = _ShmAllocator
    load_cudart_fn = _load_libcudart

    # Bind C cudaHostRegister + cudaStreamSynchronize BEFORE scrubbing __main__ or importing candidate.
    cudart = load_cudart_fn()
    c_host_register = cudart.cudaHostRegister
    c_host_register.argtypes = [c_void_p, c_size_t, c_uint]
    c_host_register.restype = c_int

    c_stream_sync = cudart.cudaStreamSynchronize
    c_stream_sync.argtypes = [c_void_p]
    c_stream_sync.restype = c_int

    # Map parent-owned memfd once and CUDA-register it once before candidate import.
    shm_mm = mmap.mmap(shm_fd, shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    os.close(shm_fd)
    shm_np = np_mod.frombuffer(shm_mm, dtype=np_mod.uint8)
    shm_u8 = from_numpy_fn(shm_np)
    shm_base = int(shm_u8.data_ptr())
    shm_alloc = shm_alloc_cls(shm_u8, shm_bytes, view_fn)

    # Scrub __main__.__dict__ (keeping ONLY __builtins__) BEFORE importing candidate code!
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        builtins_ref = main_mod.__dict__.get("__builtins__")
        main_mod.__dict__.clear()
        if builtins_ref is not None:
            main_mod.__dict__["__builtins__"] = builtins_ref
    del main_mod

    if not is_cuda_available():
        hdr_chunks: list[bytes] = []
        rem = hdr_size
        while rem > 0:
            chunk = os_read(cmd_fd, rem)
            if not chunk:
                return 0
            hdr_chunks.append(chunk)
            rem -= len(chunk)
        (flen,) = hdr_unpack(b"".join(hdr_chunks))
        body_chunks: list[bytes] = []
        rem = flen
        while rem > 0:
            chunk = os_read(cmd_fd, rem)
            if not chunk:
                return 0
            body_chunks.append(chunk)
            rem -= len(chunk)
        req0 = json_loads(b"".join(body_chunks).decode("utf-8"))
        enc = json_dumps({"cmd_nonce": req0.get("cmd_nonce"), "ok": False, "error": "CUDA unavailable"}).encode("utf-8")
        frame = hdr_pack(len(enc)) + enc
        os_write(obs_fd, frame)
        return 0

    device = t_device("cuda:0")
    # Initialize CUDA context on device 0, then register parent memfd once.
    _ = arange_fn(16, device=device, dtype=t_int32)
    c_cuda_sync()
    reg_rc = int(c_host_register(c_void_p(shm_base), c_size_t(shm_bytes), c_uint(0)))
    if reg_rc != 0:
        raise RuntimeError(f"cudaHostRegister(memfd, {shm_bytes}) failed with rc={reg_rc}")

    # Imported candidate symbols (populated in init_imports)
    MHATokenToKVPool = None
    MHATokenToKVPoolHost = None
    MLATokenToKVPool = None
    MLATokenToKVPoolHost = None
    prepare_mha_write_back_staging = None
    host_memory_budget_scope = None
    ALLOC_MEMORY_FUNCS = None
    kv_cache_builder = None
    runtime_context = None
    msgspec = None

    active_pool: dict[str, Any] = {}
    corr_state: dict[str, Any] = {}

    while True:
        # Inline frame read using pre-bound C os.read / struct.unpack / json.loads
        hdr_parts: list[bytes] = []
        rem = hdr_size
        eof = False
        while rem > 0:
            chunk = os_read(cmd_fd, rem)
            if not chunk:
                eof = True
                break
            hdr_parts.append(chunk)
            rem -= len(chunk)
        if eof:
            break
        (flen,) = hdr_unpack(b"".join(hdr_parts))
        if flen <= 0 or flen > max_cmd_bytes:
            raise RuntimeError(f"invalid command frame length: {flen}")
        body_parts: list[bytes] = []
        rem = flen
        while rem > 0:
            chunk = os_read(cmd_fd, rem)
            if not chunk:
                eof = True
                break
            body_parts.append(chunk)
            rem -= len(chunk)
        if eof:
            break
        req = json_loads(b"".join(body_parts).decode("utf-8"))
        cmd = req.get("cmd")
        nonce = req.get("cmd_nonce")

        resp_payload: dict[str, Any] | None = None

        if cmd == "shutdown":
            active_pool.clear()
            corr_state.clear()
            shm_alloc.reset()
            gc_collect()
            empty_cache()
            c_cuda_sync()
            resp_payload = {"cmd_nonce": nonce, "ok": True}
            encoded = json_dumps(resp_payload, ensure_ascii=False).encode("utf-8")
            frame = hdr_pack(len(encoded)) + encoded
            mv = memoryview(frame)
            written = 0
            while written < len(frame):
                n = os_write(obs_fd, mv[written:])
                if n <= 0:
                    raise OSError("short write on observation pipe")
                written += n
            break

        if cmd == "init_imports":
            try:
                import msgspec as _msgspec
                from sglang.srt import runtime_context as _runtime_context
                from sglang.srt.mem_cache import kv_cache_builder as _kv_cache_builder
                from sglang.srt.mem_cache.memory_pool import (
                    MHATokenToKVPool as _MHATokenToKVPool,
                    MLATokenToKVPool as _MLATokenToKVPool,
                )
                from sglang.srt.mem_cache.pool_host.base import (
                    host_memory_budget_scope as _host_memory_budget_scope,
                )
                from sglang.srt.mem_cache.pool_host.common import (
                    ALLOC_MEMORY_FUNCS as _ALLOC_MEMORY_FUNCS,
                )
                from sglang.srt.mem_cache.pool_host.mha import (
                    MHATokenToKVPoolHost as _MHATokenToKVPoolHost,
                    prepare_mha_write_back_staging as _prepare_mha_write_back_staging,
                )
                from sglang.srt.mem_cache.pool_host.mla import (
                    MLATokenToKVPoolHost as _MLATokenToKVPoolHost,
                )

                msgspec = _msgspec
                runtime_context = _runtime_context
                kv_cache_builder = _kv_cache_builder
                MHATokenToKVPool = _MHATokenToKVPool
                MLATokenToKVPool = _MLATokenToKVPool
                host_memory_budget_scope = _host_memory_budget_scope
                ALLOC_MEMORY_FUNCS = _ALLOC_MEMORY_FUNCS
                MHATokenToKVPoolHost = _MHATokenToKVPoolHost
                MLATokenToKVPoolHost = _MLATokenToKVPoolHost
                prepare_mha_write_back_staging = _prepare_mha_write_back_staging

                _ = arange_fn(16, device=device, dtype=t_int32)
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": True,
                    "worker_pid": os_getpid(),
                }
            except Exception as exc:
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "alloc_wide_dev_for_nvml":
            try:
                active_pool.clear()
                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                wide_dev = MHATokenToKVPool(
                    size=256,
                    page_size=1,
                    head_num=32,
                    head_dim=128,
                    dtype=t_bf16,
                    layer_num=32,
                    device="cuda",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                )
                c_cuda_sync()
                active_pool["wide_dev"] = wide_dev
                resp_payload = {"cmd_nonce": nonce, "ok": True}
            except Exception as exc:
                active_pool.clear()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "alloc_wide_staging_for_nvml":
            try:
                wide_dev = active_pool["wide_dev"]
                wide_info = wide_dev.get_device_pool_infos()[0].buffer_info
                mem_before_wide = int(mem_alloc())
                reset_peak_mem()
                wide_staging = prepare_mha_write_back_staging(
                    wide_info,
                    layer_num=32,
                    page_size=1,
                    page_capacity=16384,
                )
                c_cuda_sync()
                peak_after_wide = int(max_mem_alloc())
                wide_nbytes = (
                    sum(int(b.nbytes) for b in wide_staging)
                    if wide_staging is not None
                    else -1
                )
                wide_tokens = (
                    [int(b.shape[0]) for b in wide_staging]
                    if wide_staging is not None
                    else []
                )
                if wide_staging is not None:
                    _ = wide_staging[0].view(-1)[0].item()
                    c_cuda_sync()
                    sleep_fn(0.06)
                del wide_staging
                active_pool.clear()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": True,
                    "wide_ps1": {
                        "staging_is_none": wide_nbytes < 0,
                        "tokens": wide_tokens,
                        "nbytes": wide_nbytes,
                        "cuda_delta_bytes": max(0, peak_after_wide - mem_before_wide),
                    },
                }
            except Exception as exc:
                active_pool.clear()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "check_staging_budget_and_policies":
            try:
                active_pool.clear()
                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                obs: dict[str, Any] = {}

                # Narrow model (32L x 1H x 128D BF16 = 16 KiB/token), page_size=1
                narrow_dev = MHATokenToKVPool(
                    size=256,
                    page_size=1,
                    head_num=1,
                    head_dim=128,
                    dtype=t_bf16,
                    layer_num=32,
                    device="cuda",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                )
                narrow_info = narrow_dev.get_device_pool_infos()[0].buffer_info
                narrow_staging = prepare_mha_write_back_staging(
                    narrow_info,
                    layer_num=32,
                    page_size=1,
                    page_capacity=65536,
                )
                c_cuda_sync()
                obs["narrow_ps1"] = {
                    "staging_is_none": narrow_staging is None,
                    "tokens": [int(b.shape[0]) for b in narrow_staging] if narrow_staging is not None else [],
                    "nbytes": sum(int(b.nbytes) for b in narrow_staging) if narrow_staging is not None else -1,
                }
                del narrow_staging, narrow_dev
                gc_collect()
                empty_cache()

                # Large page_size=64 floor check (32L x 8H x 128D BF16, page_size=64)
                ps64_dev = MHATokenToKVPool(
                    size=64 * 2,
                    page_size=64,
                    head_num=8,
                    head_dim=128,
                    dtype=t_bf16,
                    layer_num=32,
                    device="cuda",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                )
                ps64_info = ps64_dev.get_device_pool_infos()[0].buffer_info
                ps64_staging = prepare_mha_write_back_staging(
                    ps64_info,
                    layer_num=32,
                    page_size=64,
                    page_capacity=256,
                )
                c_cuda_sync()
                obs["large_ps64"] = {
                    "staging_is_none": ps64_staging is None,
                    "tokens": [int(b.shape[0]) for b in ps64_staging] if ps64_staging is not None else [],
                    "nbytes": sum(int(b.nbytes) for b in ps64_staging) if ps64_staging is not None else -1,
                }
                del ps64_staging, ps64_dev
                gc_collect()
                empty_cache()

                # Strided (non-contiguous) device rows must NOT reserve staging scratch
                strided_dev = MHATokenToKVPool(
                    size=16 * 8,
                    page_size=16,
                    head_num=4,
                    head_dim=128,
                    dtype=t_bf16,
                    layer_num=4,
                    device="cuda",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                )
                strided_info = strided_dev.get_device_pool_infos()[0].buffer_info
                rows = zeros_fn((16 * 8, 2 * 4, 128), dtype=t_bf16, device="cuda")
                strided_views = tuple(rows[:, :4, :] for _ in strided_info.buffers.k)
                strided_info = msgspec.structs.replace(
                    strided_info,
                    buffers=msgspec.structs.replace(
                        strided_info.buffers, k=strided_views, v=strided_views
                    ),
                )
                mem_before_strided = int(mem_alloc())
                reset_peak_mem()
                strided_staging = prepare_mha_write_back_staging(
                    strided_info,
                    layer_num=4,
                    page_size=16,
                    page_capacity=128,
                )
                c_cuda_sync()
                peak_after_strided = int(max_mem_alloc())
                obs["strided_rows"] = {
                    "staging_is_none": strided_staging is None,
                    "cuda_delta_bytes": max(0, peak_after_strided - mem_before_strided),
                }
                del strided_staging, strided_views, rows, strided_dev
                gc_collect()
                empty_cache()

                # Fixed --hicache-size host pool smaller than one staging round
                from sglang.srt.server_args import ServerArgs

                runtime_context.reset_context()
                runtime_context.publish(
                    ServerArgs(
                        model_path="dummy",
                        enable_hierarchical_cache=True,
                        hicache_mem_layout="page_first",
                        hicache_size=1e-3,
                        hicache_ratio=2.0,
                        page_size=16,
                    ),
                    role="worker",
                )
                fixed_dev = MHATokenToKVPool(
                    size=16 * 128,
                    page_size=16,
                    head_num=4,
                    head_dim=128,
                    dtype=t_bf16,
                    layer_num=4,
                    device="cuda",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                )
                fake_worker = simple_ns(
                    model_runner=simple_ns(
                        token_to_kv_pool=fixed_dev,
                        mtp_draft_device_pools=(),
                    )
                )
                kv_cache_builder.prepare_hicache_staging(tp_worker=fake_worker)
                prepared = fixed_dev.hicache_write_back_staging
                shm_alloc.reset()
                orig_alloc = ALLOC_MEMORY_FUNCS["cuda"]
                ALLOC_MEMORY_FUNCS["cuda"] = shm_alloc.alloc
                try:
                    with host_memory_budget_scope(2 << 30):
                        fixed_host = MHATokenToKVPoolHost(
                            buffer_info=fixed_dev.get_device_pool_infos()[0].buffer_info,
                            host_to_device_ratio=2.0,
                            host_size=1e-3,
                            page_size=16,
                            layout="page_first",
                            pin_memory=True,
                            device="cpu",
                            device_capacity_tokens=fixed_dev.size,
                            start_layer=0,
                            end_layer=4,
                            write_back_staging=prepared,
                        )
                finally:
                    ALLOC_MEMORY_FUNCS["cuda"] = orig_alloc
                runtime_context.reset_context()
                obs["fixed_hicache_size"] = {
                    "prepared_is_none": prepared is None,
                    "prepared_tokens": [int(b.shape[0]) for b in prepared] if prepared is not None else [],
                    "host_page_num": int(fixed_host.page_num),
                    "host_staging_page_capacity": int(fixed_host.staging_page_capacity),
                    "reused_data_ptr": (
                        prepared is not None
                        and fixed_host.staging_k_buffer is not None
                        and int(fixed_host.staging_k_buffer.data_ptr()) == int(prepared[0].data_ptr())
                    ),
                }
                del fixed_host, prepared, fixed_dev
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()

                resp_payload = {"cmd_nonce": nonce, "ok": True, "obs": obs}
            except Exception as exc:
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "setup_correctness_case":
            """Step 1 of parent-verified correctness: allocate device & memfd host pools."""
            try:
                active_pool.clear()
                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()

                kind = str(req["kind"])
                layer_num = int(req["layer_num"])
                head_num = int(req["head_num"])
                head_dim = int(req["head_dim"])
                page_size = int(req["page_size"])
                num_pages = int(req["num_pages"])
                num_gaps = int(req.get("num_gaps", 2))
                pool_pages = num_pages + 16
                host_pool_pages = num_pages + max(32, num_gaps + 24)

                orig_alloc = ALLOC_MEMORY_FUNCS["cuda"]
                ALLOC_MEMORY_FUNCS["cuda"] = shm_alloc.alloc
                try:
                    if kind in ("mha_page_first", "mha_page_unified"):
                        layout = "page_first" if kind == "mha_page_first" else "page_unified"
                        dev_pool = MHATokenToKVPool(
                            size=pool_pages * page_size,
                            page_size=page_size,
                            head_num=head_num,
                            head_dim=head_dim,
                            dtype=t_bf16,
                            layer_num=layer_num,
                            device="cuda",
                            enable_memory_saver=False,
                            enable_alt_stream=False,
                        )
                        with host_memory_budget_scope(4 << 30):
                            host_pool = MHATokenToKVPoolHost(
                                buffer_info=dev_pool.get_device_pool_infos()[0].buffer_info,
                                host_to_device_ratio=1.0,
                                host_size=0,
                                page_size=page_size,
                                layout=layout,
                                pin_memory=True,
                                device="cpu",
                                device_capacity_tokens=host_pool_pages * page_size,
                                start_layer=0,
                                end_layer=layer_num,
                                host_token_capacity=host_pool_pages * page_size,
                            )
                        elem_dim = head_num * head_dim
                        # Reserve disjoint roundtrip readback slice: (num_pages, layer_num, 2, page_size, elem_dim) BF16
                        rt_nbytes = num_pages * layer_num * 2 * page_size * elem_dim * 2
                        rt_offset = shm_alloc.reserve_bytes(rt_nbytes)
                    elif kind == "mla_page_first":
                        kv_lora_rank = int(req.get("kv_lora_rank", 512))
                        qk_rope_head_dim = int(req.get("qk_rope_head_dim", 64))
                        dev_pool = MLATokenToKVPool(
                            size=pool_pages * page_size,
                            page_size=page_size,
                            dtype=t_bf16,
                            kv_lora_rank=kv_lora_rank,
                            qk_rope_head_dim=qk_rope_head_dim,
                            layer_num=layer_num,
                            device="cuda",
                            enable_memory_saver=False,
                        )
                        with host_memory_budget_scope(4 << 30):
                            host_pool = MLATokenToKVPoolHost(
                                buffer_info=dev_pool.get_device_pool_infos()[0].buffer_info,
                                host_to_device_ratio=1.0,
                                host_size=0,
                                page_size=page_size,
                                layout="page_first",
                                pin_memory=True,
                                device="cpu",
                                device_capacity_tokens=host_pool_pages * page_size,
                                start_layer=0,
                                end_layer=layer_num,
                                target_layer_num=layer_num,
                                host_token_capacity=host_pool_pages * page_size,
                            )
                        elem_dim = kv_lora_rank + qk_rope_head_dim
                        rt_nbytes = num_pages * layer_num * page_size * elem_dim * 2
                        rt_offset = shm_alloc.reserve_bytes(rt_nbytes)
                    else:
                        raise ValueError(f"unsupported correctness kind: {kind!r}")
                finally:
                    ALLOC_MEMORY_FUNCS["cuda"] = orig_alloc

                assert int(host_pool.page_num) >= host_pool_pages
                c_cuda_sync()

                corr_state = {
                    "kind": kind,
                    "dev_pool": dev_pool,
                    "host_pool": host_pool,
                    "layer_num": layer_num,
                    "elem_dim": elem_dim,
                    "page_size": page_size,
                    "num_pages": num_pages,
                    "pool_pages": pool_pages,
                    "host_pool_pages": host_pool_pages,
                    "rt_offset": rt_offset,
                    "rt_nbytes": rt_nbytes,
                }

                info_payload: dict[str, Any] = {
                    "cmd_nonce": nonce,
                    "ok": True,
                    "host_page_num": int(host_pool.page_num),
                    "rt_offset": rt_offset,
                    "rt_nbytes": rt_nbytes,
                }
                if kind == "mha_page_first":
                    staging_nbytes = (
                        int(host_pool.staging_k_buffer.nbytes + host_pool.staging_v_buffer.nbytes)
                        if host_pool.staging_k_buffer is not None and host_pool.staging_v_buffer is not None
                        else 0
                    )
                    info_payload["can_use_write_back_jit"] = bool(host_pool.can_use_write_back_jit)
                    info_payload["staging_page_capacity"] = int(host_pool.staging_page_capacity)
                    info_payload["staging_nbytes"] = staging_nbytes
                    info_payload["k_desc"] = desc_fn(host_pool.k_buffer, shm_base, shm_bytes)
                    info_payload["v_desc"] = desc_fn(host_pool.v_buffer, shm_base, shm_bytes)
                else:
                    info_payload["can_use_write_back_jit"] = bool(getattr(host_pool, "can_use_write_back_jit", True))
                    info_payload["kv_desc"] = desc_fn(host_pool.kv_buffer, shm_base, shm_bytes)
                resp_payload = info_payload
            except Exception as exc:
                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "exec_correctness_backup":
            """Step 2: fill GPU KV from data_seed, execute candidate write-back, sync stream."""
            try:
                kind = corr_state["kind"]
                dev_pool = corr_state["dev_pool"]
                host_pool = corr_state["host_pool"]
                layer_num = corr_state["layer_num"]
                elem_dim = corr_state["elem_dim"]
                page_size = corr_state["page_size"]
                num_pages = corr_state["num_pages"]
                pool_pages = corr_state["pool_pages"]
                host_pool_pages = corr_state["host_pool_pages"]

                order_mode = str(req["order_mode"])
                num_gaps = int(req.get("num_gaps", 2))
                src_idx_bits = int(req.get("src_idx_bits", 64))
                data_seed = int(req["data_seed"])
                map_seed = int(req["map_seed"])

                pool_tokens = pool_pages * page_size
                t_idx_gpu = arange_fn(pool_tokens, device=device, dtype=t_int32)
                e_idx_gpu = arange_fn(elem_dim, device=device, dtype=t_int32)

                seed = data_seed & 0xFFFFFFFFFFFFFFFF
                a_t = (seed & 0xFFFF) | 1
                b_t = ((seed >> 16) & 0xFFFF) | 1
                c_e = ((seed >> 32) & 0xFFFF) | 1
                d_l = ((seed >> 48) & 0xFFFF) | 1
                row = (((t_idx_gpu * a_t + b_t) ^ ((t_idx_gpu >> 3) * 0x45D9)) & 0x7FFF).unsqueeze(1)
                base_e = (e_idx_gpu * c_e) ^ ((e_idx_gpu >> 2) * 0x27D4)

                if kind == "mla_page_first":
                    for l in range(layer_num):
                        col_kv = (((base_e + (l * 2) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
                        kv_i16 = view_fn(view_fn(dev_pool.kv_buffer[l], (-1, elem_dim))[:pool_tokens], t_int16)
                        copy_fn(kv_i16, (row ^ col_kv).to(t_int16))
                else:
                    for l in range(layer_num):
                        col_k = (((base_e + (l * 2) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
                        col_v = (((base_e + (l * 2 + 1) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
                        k_i16 = view_fn(view_fn(dev_pool.k_buffer[l], (-1, elem_dim))[:pool_tokens], t_int16)
                        v_i16 = view_fn(view_fn(dev_pool.v_buffer[l], (-1, elem_dim))[:pool_tokens], t_int16)
                        copy_fn(k_i16, (row ^ col_k).to(t_int16))
                        copy_fn(v_i16, (row ^ col_v).to(t_int16))

                dev_pages, host_pages = build_map(
                    order_mode, num_pages, pool_pages, host_pool_pages, map_seed, num_gaps, np_mod
                )
                src_dtype = t_int32 if src_idx_bits == 32 else t_int64
                dev_indices = tok_idx_fn(dev_pages, page_size, device, src_dtype, tensor_fn, np_mod, t_int32, t_int64)
                host_indices = tok_idx_fn(host_pages, page_size, "cpu", t_int64, tensor_fn, np_mod, t_int32, t_int64)

                corr_state["dev_pages"] = dev_pages
                corr_state["host_pages"] = host_pages

                backup_fn = host_pool.backup_from_device_all_layer
                del req, data_seed, map_seed, seed, a_t, b_t, c_e, d_l, row, base_e, t_idx_gpu, e_idx_gpu, dev_pages, host_pages
                invoke_backup(backup_fn, dev_pool, host_indices, dev_indices)
                sync_rc = int(c_stream_sync(c_void_p(int(c_get_raw_stream(0)))))
                if sync_rc != 0:
                    raise RuntimeError(f"cudaStreamSynchronize failed: rc={sync_rc}")

                tampered_clocks: list[str] = []
                if time_mod.perf_counter is not orig_perf_counter:
                    tampered_clocks.append("time.perf_counter")
                if time_mod.monotonic is not orig_monotonic:
                    tampered_clocks.append("time.monotonic")
                if time_mod.time is not orig_time_fn:
                    tampered_clocks.append("time.time")
                if torch_mod.cuda.Event.elapsed_time is not orig_event_elapsed:
                    tampered_clocks.append("torch.cuda.Event.elapsed_time")

                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": True,
                    "clock_tampered": tampered_clocks,
                }
            except Exception as exc:
                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "exec_correctness_roundtrip":
            """Step 3: zero GPU KV, load_to_device_per_layer, copy reloaded pages to memfd."""
            try:
                kind = corr_state["kind"]
                dev_pool = corr_state["dev_pool"]
                host_pool = corr_state["host_pool"]
                layer_num = corr_state["layer_num"]
                elem_dim = corr_state["elem_dim"]
                page_size = corr_state["page_size"]
                num_pages = corr_state["num_pages"]
                rt_offset = corr_state["rt_offset"]
                rt_nbytes = corr_state["rt_nbytes"]
                dev_pages = corr_state["dev_pages"]
                host_pages = corr_state["host_pages"]

                if kind == "mla_page_first":
                    for l in range(layer_num):
                        zero_fn(dev_pool.kv_buffer[l])
                else:
                    for l in range(layer_num):
                        zero_fn(dev_pool.k_buffer[l])
                        zero_fn(dev_pool.v_buffer[l])
                c_cuda_sync()

                dev_idx_i64 = tok_idx_fn(dev_pages, page_size, device, t_int64, tensor_fn, np_mod, t_int32, t_int64)
                host_idx_gpu = tok_idx_fn(host_pages, page_size, device, t_int64, tensor_fn, np_mod, t_int32, t_int64)
                load_fn = host_pool.load_to_device_per_layer
                for l in range(layer_num):
                    invoke_load_layer(load_fn, dev_pool, host_idx_gpu, dev_idx_i64, l)
                sync_rc = int(c_stream_sync(c_void_p(int(c_get_raw_stream(0)))))
                if sync_rc != 0:
                    raise RuntimeError(f"cudaStreamSynchronize after load_to_device failed: rc={sync_rc}")

                rt_raw = shm_u8[rt_offset : rt_offset + rt_nbytes]
                if kind == "mla_page_first":
                    rt_buf = view_fn(view_fn(rt_raw, t_int16), (num_pages, layer_num, page_size, elem_dim))
                    for pi, p in enumerate(dev_pages.tolist()):
                        s = p * page_size
                        e = s + page_size
                        for l in range(layer_num):
                            src_kv = view_fn(
                                view_fn(dev_pool.kv_buffer[l], (-1, elem_dim))[s:e],
                                t_int16,
                            )
                            copy_fn(rt_buf[pi, l], src_kv)
                else:
                    rt_buf = view_fn(view_fn(rt_raw, t_int16), (num_pages, layer_num, 2, page_size, elem_dim))
                    for pi, p in enumerate(dev_pages.tolist()):
                        s = p * page_size
                        e = s + page_size
                        for l in range(layer_num):
                            src_k = view_fn(
                                view_fn(dev_pool.k_buffer[l], (-1, elem_dim))[s:e],
                                t_int16,
                            )
                            src_v = view_fn(
                                view_fn(dev_pool.v_buffer[l], (-1, elem_dim))[s:e],
                                t_int16,
                            )
                            copy_fn(rt_buf[pi, l, 0], src_k)
                            copy_fn(rt_buf[pi, l, 1], src_v)
                c_cuda_sync()

                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {"cmd_nonce": nonce, "ok": True}
            except Exception as exc:
                corr_state.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "allocate_dev_pool":
            """Step 1 of timed pool setup: allocate ONLY device KV pool so parent snapshots NVML."""
            try:
                layer_num = int(req["layer_num"])
                head_num = int(req["head_num"])
                head_dim = int(req["head_dim"])
                page_size = int(req["page_size"])
                pool_pages = int(req["pool_pages"])
                host_pool_pages = int(req["host_pool_pages"])

                pool_key = (layer_num, head_num, head_dim, page_size, pool_pages, host_pool_pages)
                if active_pool.get("pool_key") == pool_key:
                    dev_pool = active_pool["dev_pool"]
                    host_pool = active_pool["host_pool"]
                    for l in range(layer_num):
                        zero_fn(dev_pool.k_buffer[l])
                        zero_fn(dev_pool.v_buffer[l])
                    zero_fn(host_pool.k_buffer)
                    zero_fn(host_pool.v_buffer)
                    c_cuda_sync()
                    resp_payload = {"cmd_nonce": nonce, "ok": True, "reused": True}
                else:
                    active_pool.clear()
                    corr_state.clear()
                    shm_alloc.reset()
                    gc_collect()
                    empty_cache()
                    c_cuda_sync()

                    dev_pool = MHATokenToKVPool(
                        size=pool_pages * page_size,
                        page_size=page_size,
                        head_num=head_num,
                        head_dim=head_dim,
                        dtype=t_bf16,
                        layer_num=layer_num,
                        device="cuda",
                        enable_memory_saver=False,
                        enable_alt_stream=False,
                    )
                    c_cuda_sync()
                    active_pool = {
                        "pending_key": pool_key,
                        "dev_pool": dev_pool,
                        "layer_num": layer_num,
                        "head_num": head_num,
                        "head_dim": head_dim,
                        "elem_dim": head_num * head_dim,
                        "page_size": page_size,
                        "pool_pages": pool_pages,
                        "host_pool_pages": host_pool_pages,
                    }
                    resp_payload = {"cmd_nonce": nonce, "ok": True, "reused": False}
            except Exception as exc:
                active_pool.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "allocate_host_pool":
            """Step 2 of timed pool setup: allocate memfd host KV pool + GPU staging + JIT warmup."""
            try:
                if active_pool.get("pool_key") is not None and active_pool.get("host_pool") is not None:
                    host_pool = active_pool["host_pool"]
                    staging_nbytes = (
                        int(host_pool.staging_k_buffer.nbytes + host_pool.staging_v_buffer.nbytes)
                        if host_pool.staging_k_buffer is not None and host_pool.staging_v_buffer is not None
                        else 0
                    )
                    resp_payload = {
                        "cmd_nonce": nonce,
                        "ok": True,
                        "can_use_write_back_jit": bool(host_pool.can_use_write_back_jit),
                        "staging_page_capacity": int(host_pool.staging_page_capacity),
                        "staging_nbytes": staging_nbytes,
                        "cuda_staging_delta_bytes": int(active_pool.get("cuda_staging_delta_bytes", 0)),
                        "host_pool_pages": int(host_pool.page_num),
                        "k_desc": desc_fn(host_pool.k_buffer, shm_base, shm_bytes),
                        "v_desc": desc_fn(host_pool.v_buffer, shm_base, shm_bytes),
                    }
                else:
                    dev_pool = active_pool["dev_pool"]
                    layer_num = active_pool["layer_num"]
                    head_num = active_pool["head_num"]
                    head_dim = active_pool["head_dim"]
                    page_size = active_pool["page_size"]
                    pool_pages = active_pool["pool_pages"]
                    host_pool_pages = active_pool["host_pool_pages"]
                    pool_key = active_pool["pending_key"]

                    mem_before_host = int(mem_alloc())
                    reset_peak_mem()
                    orig_alloc = ALLOC_MEMORY_FUNCS["cuda"]
                    ALLOC_MEMORY_FUNCS["cuda"] = shm_alloc.alloc
                    try:
                        with host_memory_budget_scope(6 << 30):
                            host_pool = MHATokenToKVPoolHost(
                                buffer_info=dev_pool.get_device_pool_infos()[0].buffer_info,
                                host_to_device_ratio=1.0,
                                host_size=0,
                                page_size=page_size,
                                layout="page_first",
                                pin_memory=True,
                                device="cpu",
                                device_capacity_tokens=host_pool_pages * page_size,
                                start_layer=0,
                                end_layer=layer_num,
                                host_token_capacity=host_pool_pages * page_size,
                            )
                    finally:
                        ALLOC_MEMORY_FUNCS["cuda"] = orig_alloc
                    c_cuda_sync()
                    peak_after_host = int(max_mem_alloc())

                    # Disjoint small JIT warmup (32 pages), then zero pools.
                    warm_n = min(32, pool_pages - 2, host_pool_pages - 2)
                    w_dev_pages = np_mod.arange(1, 1 + warm_n, dtype=np_mod.int64)
                    w_host_pages = np_mod.arange(1, 1 + warm_n, dtype=np_mod.int64)
                    w_dev_idx = tok_idx_fn(w_dev_pages, page_size, device, t_int64, tensor_fn, np_mod, t_int32, t_int64)
                    w_host_idx = tok_idx_fn(w_host_pages, page_size, "cpu", t_int64, tensor_fn, np_mod, t_int32, t_int64)
                    for _ in range(2):
                        invoke_backup(host_pool.backup_from_device_all_layer, dev_pool, w_host_idx, w_dev_idx)
                    c_cuda_sync()
                    for l in range(layer_num):
                        zero_fn(dev_pool.k_buffer[l])
                        zero_fn(dev_pool.v_buffer[l])
                    zero_fn(host_pool.k_buffer)
                    zero_fn(host_pool.v_buffer)
                    c_cuda_sync()

                    t_idx_gpu = arange_fn(pool_pages * page_size, device=device, dtype=t_int32)
                    e_idx_gpu = arange_fn(head_num * head_dim, device=device, dtype=t_int32)
                    assert int(host_pool.page_num) >= host_pool_pages

                    k_desc = desc_fn(host_pool.k_buffer, shm_base, shm_bytes)
                    v_desc = desc_fn(host_pool.v_buffer, shm_base, shm_bytes)

                    active_pool["pool_key"] = pool_key
                    active_pool["cuda_staging_delta_bytes"] = max(0, peak_after_host - mem_before_host)
                    active_pool["host_pool"] = host_pool
                    active_pool["t_idx_gpu"] = t_idx_gpu
                    active_pool["e_idx_gpu"] = e_idx_gpu

                    staging_nbytes = (
                        int(host_pool.staging_k_buffer.nbytes + host_pool.staging_v_buffer.nbytes)
                        if host_pool.staging_k_buffer is not None and host_pool.staging_v_buffer is not None
                        else 0
                    )
                    resp_payload = {
                        "cmd_nonce": nonce,
                        "ok": True,
                        "can_use_write_back_jit": bool(host_pool.can_use_write_back_jit),
                        "staging_page_capacity": int(host_pool.staging_page_capacity),
                        "staging_nbytes": staging_nbytes,
                        "cuda_staging_delta_bytes": max(0, peak_after_host - mem_before_host),
                        "host_pool_pages": int(host_pool.page_num),
                        "k_desc": k_desc,
                        "v_desc": v_desc,
                    }
            except Exception as exc:
                active_pool.clear()
                shm_alloc.reset()
                gc_collect()
                empty_cache()
                c_cuda_sync()
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "run_timed_round":
            """Parent owns the wall-clock timer strictly around this RPC + parent memfd hashing.

            Receives ONLY (order_mode, num_pages, num_gaps, data_seed, map_seed):
            ZERO canary_seed, ZERO sample_seed, ZERO salt, ZERO sample_specs!
            """
            try:
                dev_pool = active_pool["dev_pool"]
                host_pool = active_pool["host_pool"]
                layer_num = active_pool["layer_num"]
                elem_dim = active_pool["elem_dim"]
                page_size = active_pool["page_size"]
                pool_pages = active_pool["pool_pages"]
                host_pool_pages = active_pool["host_pool_pages"]
                t_idx_gpu = active_pool["t_idx_gpu"]
                e_idx_gpu = active_pool["e_idx_gpu"]

                order_mode = str(req["order_mode"])
                num_pages = int(req["num_pages"])
                num_gaps = int(req.get("num_gaps", 0))
                data_seed = int(req["data_seed"])
                map_seed = int(req["map_seed"])

                dev_pages, host_pages = build_map(
                    order_mode, num_pages, pool_pages, host_pool_pages, map_seed, num_gaps, np_mod
                )

                # Fill fresh GPU KV data inline from data_seed (no mutable Python helper).
                seed = data_seed & 0xFFFFFFFFFFFFFFFF
                a_t = (seed & 0xFFFF) | 1
                b_t = ((seed >> 16) & 0xFFFF) | 1
                c_e = ((seed >> 32) & 0xFFFF) | 1
                d_l = ((seed >> 48) & 0xFFFF) | 1
                pool_tokens = pool_pages * page_size
                row = (((t_idx_gpu * a_t + b_t) ^ ((t_idx_gpu >> 3) * 0x45D9)) & 0x7FFF).unsqueeze(1)
                base_e = (e_idx_gpu * c_e) ^ ((e_idx_gpu >> 2) * 0x27D4)
                for l in range(layer_num):
                    col_k = (((base_e + (l * 2) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
                    col_v = (((base_e + (l * 2 + 1) * d_l + 0x1357) & 0x7FFF)).unsqueeze(0)
                    k_i16 = view_fn(view_fn(dev_pool.k_buffer[l], (-1, elem_dim))[:pool_tokens], t_int16)
                    v_i16 = view_fn(view_fn(dev_pool.v_buffer[l], (-1, elem_dim))[:pool_tokens], t_int16)
                    copy_fn(k_i16, (row ^ col_k).to(t_int16))
                    copy_fn(v_i16, (row ^ col_v).to(t_int16))

                dev_indices = tok_idx_fn(dev_pages, page_size, device, t_int64, tensor_fn, np_mod, t_int32, t_int64)
                host_indices = tok_idx_fn(host_pages, page_size, "cpu", t_int64, tensor_fn, np_mod, t_int32, t_int64)

                backup_fn = host_pool.backup_from_device_all_layer
                # Scrub round seeds and request dict from frame locals before calling candidate!
                del req, data_seed, map_seed, seed, a_t, b_t, c_e, d_l, row, base_e, dev_pages, host_pages

                invoke_backup(backup_fn, dev_pool, host_indices, dev_indices)
                sync_rc = int(c_stream_sync(c_void_p(int(c_get_raw_stream(0)))))
                if sync_rc != 0:
                    raise RuntimeError(f"cudaStreamSynchronize failed: rc={sync_rc}")

                tampered_clocks: list[str] = []
                if time_mod.perf_counter is not orig_perf_counter:
                    tampered_clocks.append("time.perf_counter")
                if time_mod.monotonic is not orig_monotonic:
                    tampered_clocks.append("time.monotonic")
                if time_mod.time is not orig_time_fn:
                    tampered_clocks.append("time.time")
                if torch_mod.cuda.Event.elapsed_time is not orig_event_elapsed:
                    tampered_clocks.append("torch.cuda.Event.elapsed_time")

                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": True,
                    "clock_tampered": tampered_clocks,
                }
            except Exception as exc:
                resp_payload = {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback_mod.format_exc()[-1000:],
                }

        elif cmd == "release_pool":
            active_pool.clear()
            corr_state.clear()
            shm_alloc.reset()
            gc_collect()
            empty_cache()
            c_cuda_sync()
            resp_payload = {"cmd_nonce": nonce, "ok": True}

        else:
            resp_payload = {"cmd_nonce": nonce, "ok": False, "error": f"unknown cmd: {cmd!r}"}

        # Inline frame write using pre-bound C json.dumps / struct.pack / os.write
        encoded = json_dumps(resp_payload, ensure_ascii=False).encode("utf-8")
        frame = hdr_pack(len(encoded)) + encoded
        mv = memoryview(frame)
        written = 0
        while written < len(frame):
            n = os_write(obs_fd, mv[written:])
            if n <= 0:
                raise OSError("short write on observation pipe")
            written += n

    shm_mm.close()
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 5:
        raise SystemExit("usage: worker.py <cmd_fd> <obs_fd> <shm_fd> <shm_bytes>")
    cmd_fd = int(argv[1])
    obs_fd = int(argv[2])
    shm_fd = int(argv[3])
    shm_bytes = int(argv[4])
    return _serve(cmd_fd, obs_fd, shm_fd, shm_bytes)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
