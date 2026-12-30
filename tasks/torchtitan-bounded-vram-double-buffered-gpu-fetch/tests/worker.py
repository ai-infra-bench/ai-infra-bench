#!/usr/bin/env python3
"""Observation-only unprivileged GPU worker for torchtitan-bounded-vram-double-buffered-gpu-fetch.

Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`
against a root-owned read-only snapshot of candidate `/workspace/torchtitan`,
communicating synchronously with the trusted root parent over dedicated
bidirectional O_CLOEXEC pipes.

All pre-bound C/PyTorch/OS/JSON/Tensor primitives, transport state, remote
buffer backing storage, digest extractors, and RPC handlers live strictly in
local closures inside `main()`, with private duplicated O_CLOEXEC pipe FDs,
stdout redirected to stderr, `sys.argv` scrubbed, and `__main__` globals
cleared before importing candidate code. All authoritative timing, reference
checks, NVML v2 VRAM gating, Host RSS gating, hardware drift gating, and
pass/fail verdicts live exclusively in the root parent.
"""

from __future__ import annotations


def main() -> int:
    import asyncio
    import base64
    import fcntl
    import gc
    import hashlib
    import importlib
    import itertools
    import json
    import os
    import struct
    import sys
    import time
    import traceback
    import weakref
    from typing import Any

    import torch

    if len(sys.argv) != 3:
        raise RuntimeError("worker.py expects <cmd_fd> <obs_fd>")
    raw_cmd_fd = int(sys.argv[1])
    raw_obs_fd = int(sys.argv[2])

    # Duplicate command/observation pipes to private high O_CLOEXEC FDs, close
    # original argv FDs, redirect stdout -> stderr, and scrub sys.argv BEFORE
    # importing candidate code so candidate code cannot discover or tamper with
    # the pipe FDs.
    cmd_fd = fcntl.fcntl(raw_cmd_fd, fcntl.F_DUPFD_CLOEXEC, 20)
    obs_fd = fcntl.fcntl(raw_obs_fd, fcntl.F_DUPFD_CLOEXEC, 21)
    os.close(raw_cmd_fd)
    os.close(raw_obs_fd)
    os.dup2(2, 1)
    sys.argv = ["worker.py"]

    # Pre-bind all C-level CUDA / PyTorch / OS / JSON / Tensor primitives
    # strictly as closure locals (ZERO module globals, ZERO __kwdefaults__).
    _cuda_sync = torch._C._cuda_synchronize
    _cuda_stream = torch.cuda.Stream
    _cuda_stream_ctx = torch.cuda.stream
    _cuda_event = torch.cuda.Event
    _event_sync = torch.cuda.Event.synchronize
    _empty_cache = torch.cuda.empty_cache
    _reset_peak_mem = torch.cuda.reset_peak_memory_stats
    _max_mem_alloc = torch.cuda.max_memory_allocated
    _mem_alloc = torch.cuda.memory_allocated
    _tensor_type = torch.Tensor

    _generator = torch.Generator
    _randint = torch.randint
    _randn = torch.randn
    _zeros = torch.zeros
    _empty = torch.empty
    _matmul = torch.matmul
    _stack = torch.stack
    _os_read = os.read
    _os_write = os.write
    _os_getpid = os.getpid
    _time_sleep = time.sleep
    _json_dumps = json.dumps
    _json_loads = json.loads
    _b64encode = base64.b64encode
    _sha256 = hashlib.sha256
    _import_module = importlib.import_module
    _asyncio_run = asyncio.run
    _gc_collect = gc.collect
    _format_exc = traceback.format_exc
    _itertools_count = itertools.count

    _t_detach = torch.Tensor.detach
    _t_clone = torch.Tensor.clone
    _t_copy_ = torch.Tensor.copy_
    _t_zero_ = torch.Tensor.zero_
    _t_view = torch.Tensor.view
    _t_reshape = torch.Tensor.reshape
    _t_to = torch.Tensor.to
    _t_contiguous = torch.Tensor.contiguous
    _t_numpy = torch.Tensor.numpy
    _t_sum = torch.Tensor.sum
    _t_item = torch.Tensor.item
    _t_numel = torch.Tensor.numel
    _t_bitwise_xor_ = torch.Tensor.bitwise_xor_
    _t_float = torch.Tensor.float
    _t_is_contiguous = torch.Tensor.is_contiguous

    _hdr_struct = struct.Struct(">Q")
    _max_cmd_bytes = 32 * 1024 * 1024

    _dtype_by_name: dict[str, torch.dtype] = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "int64": torch.int64,
        "uint8": torch.uint8,
    }

    # Closure-private state tables keyed by opaque object identity (weak keys)
    # so candidate code cannot inspect or mutate backing tensors or transport
    # telemetry counters via instance attributes.
    _remote_backing: weakref.WeakKeyDictionary[Any, tuple[torch.Tensor, bytes]] = (
        weakref.WeakKeyDictionary()
    )
    _memory_state: weakref.WeakKeyDictionary[Any, tuple[torch.Tensor, bytes, int, Any]] = (
        weakref.WeakKeyDictionary()
    )
    _work_state: weakref.WeakKeyDictionary[Any, tuple[Any, BaseException | None]] = (
        weakref.WeakKeyDictionary()
    )
    _transport_state: weakref.WeakKeyDictionary[Any, dict[str, Any]] = (
        weakref.WeakKeyDictionary()
    )
    _url_counter = _itertools_count()

    # Scrub __main__ module globals before importing candidate code.
    _g = globals()
    for _k in list(_g.keys()):
        if _k not in ("__name__", "__builtins__", "__doc__"):
            _g.pop(_k, None)
    del _g, _k

    def _read_exact(fd: int, n: int) -> bytes:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            data = _os_read(fd, remaining)
            if not data:
                raise EOFError("unexpected EOF on command pipe")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def _recv_frame(fd: int) -> dict[str, Any]:
        hdr = _read_exact(fd, _hdr_struct.size)
        (length,) = _hdr_struct.unpack(hdr)
        if length <= 0 or length > _max_cmd_bytes:
            raise RuntimeError(f"invalid command frame length: {length}")
        raw = _read_exact(fd, length)
        obj = _json_loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise RuntimeError("command frame must be a JSON object")
        return obj

    def _send_frame(fd: int, payload: dict[str, Any]) -> None:
        encoded = _json_dumps(payload, ensure_ascii=False).encode("utf-8")
        frame = _hdr_struct.pack(len(encoded)) + encoded
        view = memoryview(frame)
        written = 0
        while written < len(frame):
            n = _os_write(fd, view[written:])
            if n <= 0:
                raise OSError("short write on observation pipe")
            written += n

    # -----------------------------------------------------------------------
    # Opaque async CUDA DMA / CPU transport implementing _transport protocol
    # with ZERO readable/writable instance attributes (__slots__=("__weakref__",)).
    # -----------------------------------------------------------------------

    class _ObsRemoteBuffer:
        __slots__ = ("__weakref__",)

        def __init__(self, data: torch.Tensor, url: bytes) -> None:
            _remote_backing[self] = (data, url)

        def slice(self, offset: int, nbytes: int) -> "_ObsRemoteBuffer":
            data, url = _remote_backing[self]
            if offset < 0 or nbytes < 0 or offset + nbytes > _t_numel(data):
                raise ValueError(
                    f"remote slice [{offset}:{offset + nbytes}] out of bounds for {_t_numel(data)}"
                )
            return _ObsRemoteBuffer(data[offset : offset + nbytes], url)

    class _ObsMemory:
        __slots__ = ("__weakref__",)

        def __init__(
            self, tensor: torch.Tensor, url: bytes, reg_id: int, transport: "_ObsTransport"
        ) -> None:
            data = _t_view(_t_view(tensor, -1), torch.uint8)
            _memory_state[self] = (data, url, reg_id, transport)

        def to_remote_buffer(self) -> _ObsRemoteBuffer:
            data, url, _, _ = _memory_state[self]
            return _ObsRemoteBuffer(data, url)

        def to_mutable_view(self, offset: int, nbytes: int) -> torch.Tensor:
            data, _, reg_id, transport = _memory_state[self]
            st = _transport_state[transport]
            if reg_id not in st["active_regs"]:
                raise RuntimeError(f"to_mutable_view on unregistered memory id={reg_id}")
            if offset < 0 or nbytes < 0 or offset + nbytes > _t_numel(data):
                raise ValueError(
                    f"mutable view [{offset}:{offset + nbytes}] out of bounds for {_t_numel(data)}"
                )
            return data[offset : offset + nbytes]

    class _ObsWork:
        __slots__ = ("__weakref__",)

        def __init__(
            self,
            event: Any = None,
            fail_exc: BaseException | None = None,
        ) -> None:
            _work_state[self] = (event, fail_exc)

        def wait(self) -> None:
            event, fail_exc = _work_state[self]
            if fail_exc is not None:
                raise fail_exc
            if event is not None:
                _event_sync(event)

    class _ObsTransport:
        __slots__ = ("__weakref__",)

        def __init__(
            self,
            *,
            cuda_device: torch.device | None = None,
            fail_on_batch_idx: int | None = None,
            fail_exc: BaseException | None = None,
        ) -> None:
            _transport_state[self] = {
                "url": f"obs-transport-{next(_url_counter)}".encode(),
                "cuda_device": cuda_device,
                "dma_stream": _cuda_stream(device=cuda_device) if cuda_device is not None else None,
                "connected": set(),
                "next_reg_id": 0,
                "active_regs": {},
                "registered_nbytes": [],
                "unregistered_count": 0,
                "live_registered_bytes": 0,
                "peak_registered_bytes": 0,
                "live_registered_count": 0,
                "peak_registered_count": 0,
                "max_single_buffer_bytes": 0,
                "read_batch_count": 0,
                "batch_nbytes": [],
                "batch_timeouts": [],
                "total_bytes_transferred": 0,
                "closed": False,
                "fail_on_batch_idx": fail_on_batch_idx,
                "fail_exc": fail_exc,
            }

        def register_memory(self, tensor: torch.Tensor) -> _ObsMemory:
            st = _transport_state[self]
            if type(tensor) is not _tensor_type:
                raise TypeError(f"register_memory expected torch.Tensor, got {type(tensor)}")
            if _t_numel(tensor) <= 0 or not _t_is_contiguous(tensor):
                raise ValueError("register_memory requires non-empty contiguous tensor")
            nbytes = int(tensor.nbytes)
            reg_id = st["next_reg_id"]
            st["next_reg_id"] = reg_id + 1
            st["active_regs"][reg_id] = nbytes
            st["registered_nbytes"].append(nbytes)
            st["live_registered_bytes"] += nbytes
            st["live_registered_count"] += 1
            if st["live_registered_bytes"] > st["peak_registered_bytes"]:
                st["peak_registered_bytes"] = st["live_registered_bytes"]
            if st["live_registered_count"] > st["peak_registered_count"]:
                st["peak_registered_count"] = st["live_registered_count"]
            if nbytes > st["max_single_buffer_bytes"]:
                st["max_single_buffer_bytes"] = nbytes
            return _ObsMemory(tensor, st["url"], reg_id, self)

        def unregister_memory(self, memory: _ObsMemory) -> None:
            st = _transport_state[self]
            _, _, reg_id, owner = _memory_state[memory]
            if owner is not self or reg_id not in st["active_regs"]:
                raise RuntimeError(
                    f"unregister_memory on unknown/already-unregistered id={reg_id}"
                )
            nbytes = st["active_regs"].pop(reg_id)
            st["live_registered_bytes"] -= nbytes
            st["live_registered_count"] -= 1
            st["unregistered_count"] += 1

        def bind(self) -> bytes:
            return _transport_state[self]["url"]

        def connect(self, url: bytes) -> None:
            _transport_state[self]["connected"].add(url)

        def read_batch(
            self,
            transfers: list[tuple[torch.Tensor, _ObsRemoteBuffer]],
            *,
            async_op: bool,
            timeout: float,
        ) -> _ObsWork:
            st = _transport_state[self]
            batch_idx = st["read_batch_count"]
            st["read_batch_count"] = batch_idx + 1
            st["batch_timeouts"].append(float(timeout))
            resolved: list[tuple[torch.Tensor, torch.Tensor]] = []
            total = 0
            for local, remote in transfers:
                if type(local) is not _tensor_type:
                    raise TypeError(f"local destination must be torch.Tensor, got {type(local)}")
                r_data, r_url = _remote_backing[remote]
                if r_url not in st["connected"]:
                    raise RuntimeError("remote url not connected")
                if local.shape != r_data.shape:
                    raise ValueError(f"shape mismatch: local={local.shape} remote={r_data.shape}")
                total += int(_t_numel(local))
                resolved.append((local, r_data))
            st["batch_nbytes"].append(total)
            st["total_bytes_transferred"] += total

            if st["fail_on_batch_idx"] is not None and batch_idx == st["fail_on_batch_idx"]:
                return _ObsWork(
                    event=None,
                    fail_exc=st["fail_exc"] or TimeoutError("RDMA read timed out"),
                )

            dma_stream = st["dma_stream"]
            if dma_stream is not None:
                with _cuda_stream_ctx(dma_stream):
                    for local, r_data in resolved:
                        _t_copy_(local, r_data, non_blocking=True)
                    ev = _cuda_event()
                    ev.record(dma_stream)
                work = _ObsWork(event=ev)
                if not async_op:
                    work.wait()
                return work

            for local, r_data in resolved:
                _t_copy_(local, r_data, non_blocking=False)
            return _ObsWork(event=None)

        async def read_batch_async(
            self,
            transfers: list[tuple[torch.Tensor, _ObsRemoteBuffer]],
            *,
            timeout: float,
        ) -> None:
            self.read_batch(transfers, async_op=False, timeout=timeout)

        async def close_async(self) -> None:
            _transport_state[self]["closed"] = True

    def _transport_stats(tr: _ObsTransport) -> dict[str, Any]:
        st = _transport_state[tr]
        return {
            "registered_count": len(st["registered_nbytes"]),
            "unregistered_count": st["unregistered_count"],
            "live_registered_count": st["live_registered_count"],
            "live_registered_bytes": st["live_registered_bytes"],
            "peak_registered_count": st["peak_registered_count"],
            "peak_registered_bytes": st["peak_registered_bytes"],
            "max_single_buffer_bytes": st["max_single_buffer_bytes"],
            "read_batch_count": st["read_batch_count"],
            "batch_nbytes": list(st["batch_nbytes"]),
            "batch_timeouts": list(st["batch_timeouts"]),
            "total_bytes_transferred": st["total_bytes_transferred"],
            "closed": st["closed"],
        }

    # -----------------------------------------------------------------------
    # Bit-exact int16->int32->int64 salted GPU digest + verified consumer GEMM
    # -----------------------------------------------------------------------

    def _queue_bitexact_salted_digest(
        tensor: torch.Tensor,
        *,
        salt_seed: int,
        device: torch.device,
        num_projs: int = 1,
        num_samples: int = 256,
        row_chunk: int = 8192,
    ) -> dict[str, Any]:
        """Queue a bit-exact, zero-overflow int16->int32->int64 salted digest
        on current CUDA stream (~2.5 ms per 512 MiB, exact up to 1 GiB).

        Bound check: max(|int16|)=32768, max(w_col)=255, cols_i16=2048 (4096 B/row)
        => max(|int16*w_col|) = 8.36e6 < 2^31-1; max(|row_sum|) = 1.71e10 (int64);
        max(w_row)=255, rows<=262144 (1 GiB) => max(|total|) = 1.14e18 < 2^63-1.
        """
        if type(tensor) is not _tensor_type:
            return {
                "exact_tensor_type": False,
                "actual_type": f"{type(tensor).__module__}.{type(tensor).__qualname__}",
            }
        detached = _t_detach(tensor)
        contig = _t_contiguous(detached)
        raw_u8 = _t_view(_t_reshape(contig, (-1,)), torch.uint8)
        nbytes = int(_t_numel(raw_u8))

        g = _generator(device=device).manual_seed(int(salt_seed) & 0x7FFFFFFFFFFFFFFF)
        sample_idx = _randint(0, nbytes, (num_samples,), device=device, generator=g)
        samples_t = raw_u8[sample_idx]

        row_bytes = 4096
        usable = (nbytes // row_bytes) * row_bytes
        rows = usable // row_bytes
        cols_i16 = row_bytes // 2

        acc_list: list[torch.Tensor] = []
        if rows > 0:
            w_col = _randint(
                1, 256, (num_projs, cols_i16), dtype=torch.int32, device=device, generator=g
            )
            w_row = _randint(
                1, 256, (num_projs, rows), dtype=torch.int64, device=device, generator=g
            )
            mat_i16 = _t_reshape(_t_view(raw_u8[:usable], torch.int16), (rows, cols_i16))
            for p in range(num_projs):
                p_acc = _zeros((), dtype=torch.int64, device=device)
                wc = w_col[p]
                wr = w_row[p]
                for r0 in range(0, rows, row_chunk):
                    r1 = min(r0 + row_chunk, rows)
                    chunk_i32 = _t_to(mat_i16[r0:r1], torch.int32)
                    r_sums = _t_sum(chunk_i32 * wc, dim=1, dtype=torch.int64)
                    p_acc = p_acc + _t_sum(r_sums * wr[r0:r1], dtype=torch.int64)
                acc_list.append(p_acc)
        else:
            for _ in range(num_projs):
                acc_list.append(_zeros((), dtype=torch.int64, device=device))
        acc = _stack(acc_list)

        tail_sum_t = _zeros((), dtype=torch.int64, device=device)
        if usable < nbytes:
            tail = _t_to(raw_u8[usable:], torch.int64)
            w_tail = _randint(
                1, 256, (nbytes - usable,), dtype=torch.int64, device=device, generator=g
            )
            tail_sum_t = _t_sum(tail * w_tail, dtype=torch.int64)

        return {
            "exact_tensor_type": True,
            "is_cuda": bool(tensor.is_cuda),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "nbytes": nbytes,
            "_samples_t": samples_t,
            "_acc_t": acc,
            "_tail_t": tail_sum_t,
        }

    def _finalize_salted_digest(entry: dict[str, Any]) -> dict[str, Any]:
        if not entry.get("exact_tensor_type"):
            return entry
        samples_bytes = _t_numpy(_t_contiguous(_t_to(entry["_samples_t"], device="cpu"))).tobytes()
        acc_list = [
            int(x)
            for x in _t_numpy(_t_contiguous(_t_to(entry["_acc_t"], device="cpu"))).tolist()
        ]
        tail_val = int(_t_item(entry["_tail_t"]))
        return {
            "exact_tensor_type": True,
            "is_cuda": entry["is_cuda"],
            "shape": entry["shape"],
            "dtype": entry["dtype"],
            "nbytes": entry["nbytes"],
            "samples_b64": _b64encode(samples_bytes).decode("ascii"),
            "projs_i64": acc_list,
            "tail_i64": tail_val,
        }

    def _tensor_sha256(tensor: torch.Tensor) -> str:
        contig = _t_contiguous(_t_to(_t_detach(tensor), device="cpu"))
        raw = _t_numpy(_t_view(_t_reshape(contig, (-1,)), torch.uint8)).tobytes()
        return _sha256(raw).hexdigest()

    def _boxes(
        shape: tuple[int, ...], num_shards: int, dim: int
    ) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        size = shape[dim] // num_shards
        return [
            (
                tuple(i * size if d == dim else 0 for d in range(len(shape))),
                tuple(size if d == dim else n for d, n in enumerate(shape)),
            )
            for i in range(num_shards)
        ]

    def _box_index(offset: tuple[int, ...], shape: tuple[int, ...]) -> tuple[slice, ...]:
        return tuple(slice(o, o + n) for o, n in zip(offset, shape))

    def _make_seeded_tensor(
        seed: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        g = _generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        if dtype == torch.uint8:
            t = _randint(0, 256, shape, dtype=torch.uint8, generator=g)
        elif dtype == torch.int64:
            t = _randint(-1000000, 1000000, shape, dtype=torch.int64, generator=g)
        else:
            t = _t_to(_randn(shape, dtype=torch.float32, generator=g), dtype)
        return _t_to(t, device=device) if str(device) != "cpu" else t

    def _mutate_pinned_staging_inplace(buf_u8: torch.Tensor, mask_u64: int) -> None:
        """Fast 2048-byte-aligned strided XOR mutation (~1.1 ms per 512 MiB) using a
        finite-safe BF16 mantissa mask. Stride 2048B divides packed row size (2048B)
        so both packed and unpacked reconstructed tensors observe the exact same
        2048-byte-strided XOR pattern."""
        safe_mask = int(mask_u64) & 0x007F007F007F007F
        if safe_mask == 0:
            safe_mask = 0x005A003C0069001E
        usable = (_t_numel(buf_u8) // 8) * 8
        u64_view = _t_view(buf_u8[:usable], torch.int64)
        _t_bitwise_xor_(u64_view[::256], safe_mask)

    # -----------------------------------------------------------------------
    # Functional, lifecycle, stream-race, VRAM/RSS, and timed handlers
    # -----------------------------------------------------------------------

    def _run_functional_suite(m: Any, device: torch.device, seed_base: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        orig_new_transport = m.new_transport
        orig_cur_accel = torch.accelerator.current_accelerator
        orig_global_offset = m._global_offset_and_local_shape

        # 1. Config default & validation checks
        cfg_checks: dict[str, Any] = {}
        try:
            default_cfg = m.ModelStateDictTransport.Config()
            cfg_checks["has_gpu_staging_nbytes"] = hasattr(default_cfg, "gpu_staging_nbytes")
            cfg_checks["default_gpu_staging_nbytes"] = getattr(
                default_cfg, "gpu_staging_nbytes", None
            )
        except Exception as exc:
            cfg_checks["default_error"] = f"{type(exc).__name__}: {exc}"

        for bad_val, label in ((0, "zero"), (-16, "negative")):
            try:
                m.ModelStateDictTransport.Config(gpu_staging_nbytes=bad_val)
                cfg_checks[f"reject_{label}"] = "NO_ERROR"
            except Exception as exc:
                cfg_checks[f"reject_{label}"] = type(exc).__name__
        out["config_checks"] = cfg_checks

        if not cfg_checks.get("has_gpu_staging_nbytes"):
            return out

        # 2. Indivisible row exceeding gpu_staging_nbytes must raise ValueError
        row_err_checks: dict[str, Any] = {}
        try:
            m.new_transport = lambda backend: _ObsTransport(cuda_device=None)
            torch.accelerator.current_accelerator = lambda: None
            full = _make_seeded_tensor(seed_base + 1, (8, 16), torch.float32)
            boxes: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
            m._global_offset_and_local_shape = lambda tensor: boxes[id(tensor)]
            layout = {"w": m.TensorShard((0, 0), (8, 16), torch.float32)}
            sources = []
            for box in _boxes(full.shape, 2, 1):
                local = _t_contiguous(full[_box_index(*box)])
                boxes[id(local)] = box
                tr = m.ModelStateDictTransport(m.ModelStateDictTransport.Config(backend="nixl"))
                sources.append(
                    tr.register_trainer_source(
                        {"w": local},
                        generator_rank_layouts=[layout],
                        transfer_dtype=None,
                        preserve_dtype_keys=frozenset(),
                    )
                )
                _asyncio_run(tr.prepare_transfer({"w": local}))
            gen = m.ModelStateDictTransport(
                m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=24)
            )
            try:
                gen.connect_generator_gpu([layout], sources=sources, rank=0, generator_index=0)
                row_err_checks["packed_row_too_large"] = "NO_ERROR"
            except Exception as exc:
                row_err_checks["packed_row_too_large"] = type(exc).__name__

            m._global_offset_and_local_shape = orig_global_offset
            t_small = {"x": _make_seeded_tensor(seed_base + 2, (4,), torch.float32)}
            lay_small = m.shard_layout(t_small)
            tr2 = m.ModelStateDictTransport(m.ModelStateDictTransport.Config(backend="nixl"))
            src2 = tr2.register_trainer_source(
                t_small,
                generator_rank_layouts=[lay_small],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
            gen2 = m.ModelStateDictTransport(
                m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=2)
            )
            try:
                gen2.connect_generator_gpu([lay_small], sources=[src2], rank=0, generator_index=0)
                row_err_checks["unpacked_elem_too_large"] = "NO_ERROR"
            except Exception as exc:
                row_err_checks["unpacked_elem_too_large"] = type(exc).__name__
        finally:
            m.new_transport = orig_new_transport
            torch.accelerator.current_accelerator = orig_cur_accel
            m._global_offset_and_local_shape = orig_global_offset
        out["row_error_checks"] = row_err_checks

        # 3. Cross-group chunking, multi-pass freshness, timeout & out-of-order lifecycle
        lifecycle_results: dict[str, Any] = {}
        for mode_name, use_cuda in (("cpu", False), ("cuda", True)):
            try:
                t_cap = 24
                min_bw = 100e6
                cfg = m.ModelStateDictTransport.Config(
                    backend="nixl", gpu_staging_nbytes=t_cap, min_read_bytes_per_s=min_bw
                )
                created_transports: list[_ObsTransport] = []

                def _make_tr(backend: str) -> _ObsTransport:
                    tr = _ObsTransport(cuda_device=(device if use_cuda else None))
                    created_transports.append(tr)
                    return tr

                m.new_transport = _make_tr
                if not use_cuda:
                    torch.accelerator.current_accelerator = lambda: None
                else:
                    torch.accelerator.current_accelerator = orig_cur_accel

                base_tensors = {
                    "a": _make_seeded_tensor(seed_base + 10, (4,), torch.float32),
                    "b": _make_seeded_tensor(seed_base + 11, (4,), torch.float32),
                    "c": _make_seeded_tensor(seed_base + 12, (4,), torch.float32),
                }
                layout = m.shard_layout(base_tensors)
                trainer = m.ModelStateDictTransport(cfg)
                source = trainer.register_trainer_source(
                    base_tensors,
                    generator_rank_layouts=[layout],
                    transfer_dtype=None,
                    preserve_dtype_keys=frozenset(),
                )
                generator = m.ModelStateDictTransport(cfg)
                gen_tr = created_transports[-1]
                gen_st = _transport_state[gen_tr]
                generator.connect_generator_gpu(
                    [{k: shard} for k, shard in layout.items()],
                    sources=[source],
                    rank=0,
                    generator_index=0,
                )

                pass_hashes: list[dict[str, str]] = []
                pass_live_after: list[int] = []
                for p in range(3):
                    target = {
                        k: _make_seeded_tensor(seed_base + 100 * (p + 1) + idx, (4,), torch.float32)
                        for idx, k in enumerate(("a", "b", "c"))
                    }
                    _asyncio_run(trainer.prepare_transfer(target))
                    p_obs: dict[str, str] = {}
                    for k in ("a", "b", "c"):
                        dst = {
                            k: _zeros(
                                (4,), dtype=torch.float32, device=(device if use_cuda else "cpu")
                            )
                        }
                        ret_keys = list(generator.read_into(dst))
                        if ret_keys != [k]:
                            raise RuntimeError(f"read_into returned {ret_keys}, expected {[k]}")
                        if use_cuda:
                            _cuda_sync()
                        p_obs[k] = _tensor_sha256(dst[k])
                    pass_hashes.append(p_obs)
                    pass_live_after.append(int(gen_st["live_registered_count"]))

                dst_a = {
                    "a": _zeros((4,), dtype=torch.float32, device=(device if use_cuda else "cpu"))
                }
                generator.read_into(dst_a)
                ooo_err = "NO_ERROR"
                try:
                    generator.read_into(
                        {
                            "c": _zeros(
                                (4,), dtype=torch.float32, device=(device if use_cuda else "cpu")
                            )
                        }
                    )
                except Exception as exc:
                    ooo_err = type(exc).__name__

                dst_b = {
                    "b": _zeros((4,), dtype=torch.float32, device=(device if use_cuda else "cpu"))
                }
                dst_c = {
                    "c": _zeros((4,), dtype=torch.float32, device=(device if use_cuda else "cpu"))
                }
                generator.read_into(dst_b)
                generator.read_into(dst_c)
                if use_cuda:
                    _cuda_sync()
                recovery_hashes = {
                    "a": _tensor_sha256(dst_a["a"]),
                    "b": _tensor_sha256(dst_b["b"]),
                    "c": _tensor_sha256(dst_c["c"]),
                }

                gen_st["fail_on_batch_idx"] = int(gen_st["read_batch_count"]) + 1
                gen_st["fail_exc"] = TimeoutError("simulated RDMA timeout")
                reg_before_fail = len(gen_st["registered_nbytes"])
                unreg_before_fail = int(gen_st["unregistered_count"])
                generator.read_into(
                    {
                        "a": _zeros(
                            (4,), dtype=torch.float32, device=(device if use_cuda else "cpu")
                        )
                    }
                )
                timeout_err = "NO_ERROR"
                try:
                    generator.read_into(
                        {
                            "b": _zeros(
                                (4,), dtype=torch.float32, device=(device if use_cuda else "cpu")
                            )
                        }
                    )
                except Exception as exc:
                    timeout_err = type(exc).__name__
                reg_after_fail = len(gen_st["registered_nbytes"])
                unreg_after_fail = int(gen_st["unregistered_count"])

                reuse_err = "NO_ERROR"
                try:
                    generator.read_into(
                        {
                            "b": _zeros(
                                (4,), dtype=torch.float32, device=(device if use_cuda else "cpu")
                            )
                        }
                    )
                except Exception as exc:
                    reuse_err = type(exc).__name__

                _asyncio_run(generator.close())
                lifecycle_results[mode_name] = {
                    "ok": True,
                    "pass_hashes": pass_hashes,
                    "pass_live_after": pass_live_after,
                    "ooo_err": ooo_err,
                    "recovery_hashes": recovery_hashes,
                    "timeout_err": timeout_err,
                    "reg_delta_on_fail": reg_after_fail - reg_before_fail,
                    "unreg_delta_on_fail": unreg_after_fail - unreg_before_fail,
                    "reuse_err": reuse_err,
                    "transport_stats": _transport_stats(gen_tr),
                }
            except Exception as exc:
                lifecycle_results[mode_name] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": _format_exc()[-1000:],
                }
            finally:
                m.new_transport = orig_new_transport
                torch.accelerator.current_accelerator = orig_cur_accel
        out["lifecycle"] = lifecycle_results

        # 4. Oversized + strided/packed + multi-trainer + mixed-dtype + odd-alignment + single-chunk + empty
        complex_results: dict[str, Any] = {}
        try:
            cap = 192
            cfg = m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=cap)
            gen_trs: list[_ObsTransport] = []

            def _make_cuda_tr(backend: str) -> _ObsTransport:
                tr = _ObsTransport(cuda_device=device)
                gen_trs.append(tr)
                return tr

            m.new_transport = _make_cuda_tr
            torch.accelerator.current_accelerator = orig_cur_accel
            boxes_map: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
            m._global_offset_and_local_shape = lambda tensor: boxes_map[id(tensor)]

            full_tensors = {
                "packed_2d": _make_seeded_tensor(seed_base + 201, (64, 48), torch.float32),
                "packed_3d": _make_seeded_tensor(seed_base + 202, (16, 12, 8), torch.bfloat16),
                "unpacked_2d": _make_seeded_tensor(seed_base + 203, (40, 24), torch.float16),
                "odd_u8": _make_seeded_tensor(seed_base + 204, (17,), torch.uint8),
                "odd_i64": _make_seeded_tensor(seed_base + 205, (31,), torch.int64),
                "cast_bf16": _make_seeded_tensor(seed_base + 206, (20, 16), torch.float32),
            }
            gen_layout = {
                "packed_2d": m.TensorShard((0, 0), (64, 48), torch.float32),
                "packed_3d": m.TensorShard((0, 0, 0), (16, 12, 8), torch.bfloat16),
                "unpacked_2d": m.TensorShard((0, 0), (40, 24), torch.float16),
                "odd_u8": m.TensorShard((0,), (17,), torch.uint8),
                "odd_i64": m.TensorShard((0,), (31,), torch.int64),
                "cast_bf16": m.TensorShard((0, 0), (20, 16), torch.bfloat16),
            }
            p2d_boxes = _boxes((64, 48), 4, 1)
            p3d_boxes = _boxes((16, 12, 8), 4, 1)
            u2d_boxes = _boxes((40, 24), 4, 0)
            cast_boxes = _boxes((20, 16), 4, 0)

            sources = []
            for r in range(4):
                sd_r = {
                    "packed_2d": _t_contiguous(full_tensors["packed_2d"][_box_index(*p2d_boxes[r])]),
                    "packed_3d": _t_contiguous(full_tensors["packed_3d"][_box_index(*p3d_boxes[r])]),
                    "unpacked_2d": _t_contiguous(
                        full_tensors["unpacked_2d"][_box_index(*u2d_boxes[r])]
                    ),
                    "odd_u8": _t_clone(full_tensors["odd_u8"]),
                    "odd_i64": _t_clone(full_tensors["odd_i64"]),
                    "cast_bf16": _t_contiguous(
                        full_tensors["cast_bf16"][_box_index(*cast_boxes[r])]
                    ),
                }
                boxes_map[id(sd_r["packed_2d"])] = p2d_boxes[r]
                boxes_map[id(sd_r["packed_3d"])] = p3d_boxes[r]
                boxes_map[id(sd_r["unpacked_2d"])] = u2d_boxes[r]
                boxes_map[id(sd_r["odd_u8"])] = ((0,), (17,))
                boxes_map[id(sd_r["odd_i64"])] = ((0,), (31,))
                boxes_map[id(sd_r["cast_bf16"])] = cast_boxes[r]
                tr = m.ModelStateDictTransport(cfg)
                sources.append(
                    tr.register_trainer_source(
                        sd_r,
                        generator_rank_layouts=[gen_layout],
                        transfer_dtype=torch.bfloat16,
                        preserve_dtype_keys=frozenset(
                            {"packed_2d", "packed_3d", "unpacked_2d", "odd_u8", "odd_i64"}
                        ),
                    )
                )
                _asyncio_run(tr.prepare_transfer(sd_r))

            load_groups = [
                {"odd_u8": gen_layout["odd_u8"], "packed_2d": gen_layout["packed_2d"]},
                {"packed_3d": gen_layout["packed_3d"], "odd_i64": gen_layout["odd_i64"]},
                {"unpacked_2d": gen_layout["unpacked_2d"], "cast_bf16": gen_layout["cast_bf16"]},
            ]
            gen = m.ModelStateDictTransport(cfg)
            gen_tr = gen_trs[-1]
            gen.connect_generator_gpu(load_groups, sources=sources, rank=0, generator_index=0)

            reconstructed_hashes: dict[str, str] = {}
            for grp in load_groups:
                dst_grp = {k: _zeros(sh.shape, dtype=sh.dtype, device=device) for k, sh in grp.items()}
                gen.read_into(dst_grp)
                _cuda_sync()
                for k, t in dst_grp.items():
                    reconstructed_hashes[k] = _tensor_sha256(t)
            complex_results["multi_trainer_packed"] = {
                "ok": True,
                "hashes": reconstructed_hashes,
                "transport_stats": _transport_stats(gen_tr),
            }

            m._global_offset_and_local_shape = orig_global_offset
            cfg_1 = m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=4096)
            t_one = {"s": _make_seeded_tensor(seed_base + 301, (16,), torch.float32)}
            lay_one = m.shard_layout(t_one)
            tr_one = m.ModelStateDictTransport(cfg_1)
            src_one = tr_one.register_trainer_source(
                t_one,
                generator_rank_layouts=[lay_one],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
            _asyncio_run(tr_one.prepare_transfer(t_one))
            gen_one = m.ModelStateDictTransport(cfg_1)
            gen_one_tr = gen_trs[-1]
            gen_one.connect_generator_gpu([lay_one], sources=[src_one], rank=0, generator_index=0)
            dst_one = {"s": _zeros((16,), dtype=torch.float32, device=device)}
            gen_one.read_into(dst_one)
            _cuda_sync()
            complex_results["single_chunk"] = {
                "ok": True,
                "hash": _tensor_sha256(dst_one["s"]),
                "transport_stats": _transport_stats(gen_one_tr),
            }

            t_empty = {"e": _zeros((0,), dtype=torch.float32)}
            lay_empty = m.shard_layout(t_empty)
            tr_empty = m.ModelStateDictTransport(cfg_1)
            src_empty = tr_empty.register_trainer_source(
                t_empty,
                generator_rank_layouts=[lay_empty],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
            _asyncio_run(tr_empty.prepare_transfer(t_empty))
            gen_empty = m.ModelStateDictTransport(cfg_1)
            gen_empty_tr = gen_trs[-1]
            gen_empty.connect_generator_gpu(
                [lay_empty], sources=[src_empty], rank=0, generator_index=0
            )
            dst_empty = {"e": _zeros((0,), dtype=torch.float32, device=device)}
            gen_empty.read_into(dst_empty)
            complex_results["empty_load"] = {
                "ok": True,
                "transport_stats": _transport_stats(gen_empty_tr),
            }

            boxes_map.clear()
            m._global_offset_and_local_shape = lambda tensor: boxes_map[id(tensor)]
            pf_full = {
                "pk": _make_seeded_tensor(seed_base + 401, (16, 12), torch.float32),
                "un": _make_seeded_tensor(seed_base + 402, (12, 8), torch.bfloat16),
            }
            pf_layout = {
                "pk": m.TensorShard((0, 0), (16, 12), torch.float32),
                "un": m.TensorShard((0, 0), (12, 8), torch.bfloat16),
            }
            pk_b = _boxes((16, 12), 2, 1)
            un_b = _boxes((12, 8), 2, 0)
            pf_sources = []
            for r in range(2):
                sd_r = {
                    "pk": _t_contiguous(pf_full["pk"][_box_index(*pk_b[r])]),
                    "un": _t_contiguous(pf_full["un"][_box_index(*un_b[r])]),
                }
                boxes_map[id(sd_r["pk"])] = pk_b[r]
                boxes_map[id(sd_r["un"])] = un_b[r]
                tr_pf = m.ModelStateDictTransport(cfg_1)
                pf_sources.append(
                    tr_pf.register_trainer_source(
                        sd_r,
                        generator_rank_layouts=[pf_layout],
                        transfer_dtype=None,
                        preserve_dtype_keys=frozenset(),
                    )
                )
                _asyncio_run(tr_pf.prepare_transfer(sd_r))

            prefetched = {
                "pk": _zeros((16, 12), dtype=torch.float32),
                "un": _zeros((12, 8), dtype=torch.bfloat16),
            }
            boxes_map[id(prefetched["pk"])] = ((0, 0), (16, 12))
            boxes_map[id(prefetched["un"])] = ((0, 0), (12, 8))
            gen_pf = m.ModelStateDictTransport(cfg_1)
            gen_pf.connect_generator(
                prefetched,
                load_groups=[["pk", "un"]],
                sources=pf_sources,
                rank=0,
                generator_index=0,
            )
            _asyncio_run(gen_pf.read())
            loaded_pf = {
                "pk": _zeros((16, 12), dtype=torch.float32, device=device),
                "un": _zeros((12, 8), dtype=torch.bfloat16, device=device),
            }
            gen_pf.copy_prefetched_(loaded_pf)
            _cuda_sync()
            complex_results["cpu_prefetch_nonreg"] = {
                "ok": True,
                "hashes": {k: _tensor_sha256(v) for k, v in loaded_pf.items()},
            }
        except Exception as exc:
            complex_results["error"] = f"{type(exc).__name__}: {exc}"
            complex_results["traceback"] = _format_exc()[-1000:]
        finally:
            m.new_transport = orig_new_transport
            torch.accelerator.current_accelerator = orig_cur_accel
            m._global_offset_and_local_shape = orig_global_offset
        out["complex_cases"] = complex_results
        return out

    def _run_stream_race_test(m: Any, device: torch.device, seed_base: int) -> dict[str, Any]:
        orig_new_transport = m.new_transport
        try:
            cap = 8 * 1024 * 1024
            num_groups = 6
            elems = cap // 2
            cfg = m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=cap)
            trs: list[_ObsTransport] = []

            def _mk(backend: str) -> _ObsTransport:
                tr = _ObsTransport(cuda_device=device)
                trs.append(tr)
                return tr

            m.new_transport = _mk
            src_tensors = {
                f"g{i}": _make_seeded_tensor(seed_base + i, (elems,), torch.bfloat16)
                for i in range(num_groups)
            }
            layout = m.shard_layout(src_tensors)
            trainer = m.ModelStateDictTransport(cfg)
            source = trainer.register_trainer_source(
                src_tensors,
                generator_rank_layouts=[layout],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
            _asyncio_run(trainer.prepare_transfer(src_tensors))

            gen = m.ModelStateDictTransport(cfg)
            gen_tr = trs[-1]
            gen.connect_generator_gpu(
                [{f"g{i}": layout[f"g{i}"]} for i in range(num_groups)],
                sources=[source],
                rank=0,
                generator_index=0,
            )

            g_stall = _generator(device=device).manual_seed(12345)
            stall_a = _t_to(
                _randn((4096, 4096), dtype=torch.float32, device=device, generator=g_stall),
                torch.bfloat16,
            )
            stall_b = _t_to(
                _randn((4096, 4096), dtype=torch.float32, device=device, generator=g_stall),
                torch.bfloat16,
            )
            stall_c = _empty((4096, 4096), dtype=torch.bfloat16, device=device)
            _cuda_sync()

            dests = {
                f"g{i}": _zeros((elems,), dtype=torch.bfloat16, device=device)
                for i in range(num_groups)
            }
            for i in range(num_groups):
                if i in (1, 2, 3):
                    for _ in range(18):
                        _matmul(stall_a, stall_b, out=stall_c)
                gen.read_into({f"g{i}": dests[f"g{i}"]})

            queued = {
                f"g{i}": _queue_bitexact_salted_digest(
                    dests[f"g{i}"], salt_seed=seed_base + 900 + i, device=device
                )
                for i in range(num_groups)
            }
            _cuda_sync()
            digests = {k: _finalize_salted_digest(v) for k, v in queued.items()}
            t_stats = _transport_stats(gen_tr)
            del stall_a, stall_b, stall_c, dests, src_tensors, trainer, gen
            _gc_collect()
            _empty_cache()
            return {
                "ok": True,
                "digests": digests,
                "transport_stats": t_stats,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": _format_exc()[-1000:],
            }
        finally:
            m.new_transport = orig_new_transport

    def _run_oversized_memory_stress(
        m: Any, device: torch.device, seed_base: int, salt_seed: int
    ) -> dict[str, Any]:
        orig_new_transport = m.new_transport
        try:
            cap = 32 * 1024 * 1024
            cfg = m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=cap)
            trs: list[_ObsTransport] = []

            def _mk(backend: str) -> _ObsTransport:
                tr = _ObsTransport(cuda_device=device)
                trs.append(tr)
                return tr

            m.new_transport = _mk
            group_specs = [
                ("small_pre", (16 * 1024 * 1024,), torch.bfloat16),    # 32 MiB
                ("giant_table", (512 * 1024 * 1024,), torch.bfloat16),  # 1024 MiB
                ("small_post", (16 * 1024 * 1024,), torch.bfloat16),   # 32 MiB
            ]
            trainer_sd: dict[str, torch.Tensor] = {}
            for idx, (k, shape, dtype) in enumerate(group_specs):
                tile_elems = 8 * 1024 * 1024
                tile = _make_seeded_tensor(seed_base + idx, (tile_elems,), dtype)
                n_reps = shape[0] // tile_elems
                t = _empty(shape, dtype=dtype)
                for r in range(n_reps):
                    s0 = r * tile_elems
                    _t_copy_(t[s0 : s0 + tile_elems], tile)
                    t[s0 : s0 + 64] = t[s0 : s0 + 64] + float((r % 17) + 1) * 0.125
                trainer_sd[k] = t

            layout = m.shard_layout(trainer_sd)
            trainer = m.ModelStateDictTransport(cfg)
            source = trainer.register_trainer_source(
                trainer_sd,
                generator_rank_layouts=[layout],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
            _asyncio_run(trainer.prepare_transfer(trainer_sd))
            del trainer_sd
            _gc_collect()

            gen = m.ModelStateDictTransport(cfg)
            gen_tr = trs[-1]
            gen.connect_generator_gpu(
                [{k: layout[k]} for k, _, _ in group_specs],
                sources=[source],
                rank=0,
                generator_index=0,
            )

            _empty_cache()
            _reset_peak_mem(device)
            mem_before = int(_mem_alloc(device))

            digests: dict[str, Any] = {}
            for idx, (k, shape, dtype) in enumerate(group_specs):
                dst = _zeros(shape, dtype=dtype, device=device)
                gen.read_into({k: dst})
                q = _queue_bitexact_salted_digest(
                    dst, salt_seed=salt_seed + idx, device=device, row_chunk=4096
                )
                _cuda_sync()
                digests[k] = _finalize_salted_digest(q)
                del dst
                _empty_cache()

            peak_alloc_delta = int(_max_mem_alloc(device)) - mem_before
            t_stats = _transport_stats(gen_tr)
            del gen, trainer, source
            _gc_collect()
            _empty_cache()
            return {
                "ok": True,
                "digests": digests,
                "peak_alloc_delta_bytes": peak_alloc_delta,
                "transport_stats": t_stats,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": _format_exc()[-1000:],
            }
        finally:
            m.new_transport = orig_new_transport

    # -----------------------------------------------------------------------
    # Timed multi-group pipelined GPU fetch workload manager (zero dynamic
    # GPU allocations and batched pass-level RNG + single trial-end D2H copy).
    # -----------------------------------------------------------------------

    timed_workloads: dict[str, dict[str, Any]] = {}

    def _setup_timed_workload(m: Any, device: torch.device, spec: dict[str, Any]) -> dict[str, Any]:
        wname = str(spec["name"])
        cap = int(spec["gpu_staging_nbytes"])
        base_seed = int(spec["base_seed"])
        groups_spec: list[dict[str, Any]] = list(spec["groups"])
        packed_ranks = int(spec.get("packed_ranks", 1))
        consumer_repeats = int(spec.get("consumer_repeats", 1))
        consumer_n = int(spec.get("consumer_n", 2048))

        orig_new_transport = m.new_transport
        orig_global_offset = m._global_offset_and_local_shape
        try:
            cfg = m.ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=cap)
            trs: list[_ObsTransport] = []

            def _mk(backend: str) -> _ObsTransport:
                tr = _ObsTransport(cuda_device=device)
                trs.append(tr)
                return tr

            m.new_transport = _mk
            boxes_map: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
            if packed_ranks > 1:
                m._global_offset_and_local_shape = lambda tensor: boxes_map[id(tensor)]

            gen_layout: dict[str, Any] = {}
            full_map: dict[str, torch.Tensor] = {}
            load_groups: list[dict[str, Any]] = []
            for g_idx, g_spec in enumerate(groups_spec):
                grp_dict: dict[str, Any] = {}
                for k_idx, item in enumerate(g_spec["tensors"]):
                    key = str(item["key"])
                    shape = tuple(int(x) for x in item["shape"])
                    dtype = _dtype_by_name[str(item["dtype"])]
                    n_elems = 1
                    for d in shape:
                        n_elems *= d
                    tile_elems = min(n_elems, 2 * 1024 * 1024)
                    tile = _make_seeded_tensor(base_seed + g_idx * 100 + k_idx, (tile_elems,), dtype)
                    flat = _empty((n_elems,), dtype=dtype)
                    off = 0
                    step_idx = 0
                    while off < n_elems:
                        take = min(tile_elems, n_elems - off)
                        _t_copy_(flat[off : off + take], tile[:take])
                        if dtype in (torch.bfloat16, torch.float32, torch.float16):
                            flat[off : off + min(32, take)] = (
                                flat[off : off + min(32, take)] + float((step_idx % 13) + 1) * 0.25
                            )
                        off += take
                        step_idx += 1
                    full_map[key] = _t_reshape(flat, shape)
                    sh = m.TensorShard((0,) * len(shape), shape, dtype)
                    gen_layout[key] = sh
                    grp_dict[key] = sh
                load_groups.append(grp_dict)

            trainers: list[Any] = []
            sources: list[Any] = []
            if packed_ranks == 1:
                tr = m.ModelStateDictTransport(cfg)
                src = tr.register_trainer_source(
                    full_map,
                    generator_rank_layouts=[gen_layout],
                    transfer_dtype=None,
                    preserve_dtype_keys=frozenset(),
                )
                _asyncio_run(tr.prepare_transfer(full_map))
                trainers.append(tr)
                sources.append(src)
            else:
                packed_keys = {
                    str(item["key"])
                    for g_spec in groups_spec
                    for item in g_spec["tensors"]
                    if item.get("packed", False)
                }
                for r in range(packed_ranks):
                    sd_r: dict[str, torch.Tensor] = {}
                    for key, full_t in full_map.items():
                        split_dim = 1 if (key in packed_keys and full_t.ndim >= 2) else 0
                        box = _boxes(tuple(full_t.shape), packed_ranks, split_dim)[r]
                        local_t = _t_contiguous(full_t[_box_index(*box)])
                        boxes_map[id(local_t)] = box
                        sd_r[key] = local_t
                    tr = m.ModelStateDictTransport(cfg)
                    src = tr.register_trainer_source(
                        sd_r,
                        generator_rank_layouts=[gen_layout],
                        transfer_dtype=None,
                        preserve_dtype_keys=frozenset(),
                    )
                    _asyncio_run(tr.prepare_transfer(sd_r))
                    trainers.append(tr)
                    sources.append(src)

            del full_map
            _gc_collect()

            gen = m.ModelStateDictTransport(cfg)
            gen_tr = trs[-1]
            gen.connect_generator_gpu(load_groups, sources=sources, rank=0, generator_index=0)

            dest_groups: list[dict[str, torch.Tensor]] = [
                {k: _zeros(sh.shape, dtype=sh.dtype, device=device) for k, sh in grp.items()}
                for grp in load_groups
            ]
            g_probe = _generator(device=device).manual_seed(base_seed + 7777)
            probe_b = (
                _t_to(
                    _randn(
                        (2048, consumer_n), dtype=torch.float32, device=device, generator=g_probe
                    ),
                    torch.bfloat16,
                )
                * 0.01
            )
            tensor_list = [t for grp in dest_groups for t in grp.values()]
            max_rows = max(int(t.nbytes) // (2 * 2048) for t in tensor_list)
            min_rows = min(int(t.nbytes) // (2 * 2048) for t in tensor_list)
            min_nbytes = min(int(t.nbytes) for t in tensor_list)
            max_d_rows = max(int(t.nbytes) // 4096 for t in tensor_list)
            consumer_out = _empty((max_rows, consumer_n), dtype=torch.bfloat16, device=device)
            proj_tmp = _empty((max_rows, 4), dtype=torch.bfloat16, device=device)
            digest_i32_buf = _empty((8192, 2048), dtype=torch.int32, device=device)

            timed_workloads[wname] = {
                "trainers": trainers,
                "sources": sources,
                "generator": gen,
                "gen_transport": gen_tr,
                "dest_groups": dest_groups,
                "probe_b": probe_b,
                "consumer_out": consumer_out,
                "proj_tmp": proj_tmp,
                "digest_i32_buf": digest_i32_buf,
                "consumer_repeats": consumer_repeats,
                "consumer_n": consumer_n,
                "n_tensors": len(tensor_list),
                "max_rows": max_rows,
                "min_rows": min_rows,
                "min_nbytes": min_nbytes,
                "max_d_rows": max_d_rows,
                "cap": cap,
            }
            return {
                "ok": True,
                "trainer_staging_bytes": [
                    int(_t_numel(_remote_backing[s.remote_buffer][0])) for s in sources
                ],
            }
        finally:
            m.new_transport = orig_new_transport
            m._global_offset_and_local_shape = orig_global_offset

    def _run_timed_workload(
        device: torch.device,
        wname: str,
        pass_masks: list[int],
        pass_salts: list[int],
        *,
        is_warmup: bool = False,
    ) -> dict[str, Any]:
        state = timed_workloads[wname]
        sources = state["sources"]
        gen = state["generator"]
        gen_tr: _ObsTransport = state["gen_transport"]
        dest_groups: list[dict[str, torch.Tensor]] = state["dest_groups"]
        probe_b: torch.Tensor = state["probe_b"]
        consumer_out: torch.Tensor = state["consumer_out"]
        proj_tmp: torch.Tensor = state["proj_tmp"]
        digest_i32_buf: torch.Tensor = state["digest_i32_buf"]
        consumer_repeats: int = state["consumer_repeats"]
        consumer_n: int = state["consumer_n"]
        n_tensors: int = state["n_tensors"]
        max_rows: int = state["max_rows"]
        min_rows: int = state["min_rows"]
        min_nbytes: int = state["min_nbytes"]
        max_d_rows: int = state["max_d_rows"]

        all_samples_gpu: list[torch.Tensor] = []
        all_projs_gpu: list[torch.Tensor] = []
        all_c_projs_gpu: list[torch.Tensor] = []
        all_c_samples_gpu: list[torch.Tensor] = []
        exact_types_ok = True
        all_cuda_ok = True

        for p_idx, mask_u64 in enumerate(pass_masks):
            # 1. Apply fresh per-pass os.urandom mutation to trainer remote staging
            for src in sources:
                buf_u8, _ = _remote_backing[src.remote_buffer]
                _mutate_pinned_staging_inplace(buf_u8, mask_u64)

            # 2. Zero destination tensors so deferred-fill or skipped copies fail
            for grp in dest_groups:
                for dst in grp.values():
                    _t_zero_(dst)

            # 3. Generate ALL pass-level salted weights in 7 batched GPU RNG calls
            p_salt = int(pass_salts[p_idx]) if p_idx < len(pass_salts) else (30000 + p_idx)
            g_p = _generator(device=device).manual_seed(p_salt & 0x7FFFFFFFFFFFFFFF)
            v_col_bf16 = _t_to(
                _randn((consumer_n, 4), dtype=torch.float32, device=device, generator=g_p),
                torch.bfloat16,
            )
            v_row_all = _randn((n_tensors, max_rows, 4), dtype=torch.float32, device=device, generator=g_p)
            c_s_rows = _randint(0, min_rows, (n_tensors, 64), device=device, generator=g_p)
            c_s_cols = _randint(0, consumer_n, (n_tensors, 64), device=device, generator=g_p)
            w_col_d = _randint(1, 256, (n_tensors, 2048), dtype=torch.int32, device=device, generator=g_p)
            w_row_d = _randint(1, 256, (n_tensors, max_d_rows), dtype=torch.int64, device=device, generator=g_p)
            d_sample_idx = _randint(0, min_nbytes, (n_tensors, 256), device=device, generator=g_p)

            # 4. Pipelined multi-group gpu_fetch overlapped with verified consumer GEMM + digest
            t_idx = 0
            p_samples_list: list[torch.Tensor] = []
            p_projs_list: list[torch.Tensor] = []
            p_c_projs_list: list[torch.Tensor] = []
            p_c_samples_list: list[torch.Tensor] = []

            for grp in dest_groups:
                gen.read_into(grp)
                for dst in grp.values():
                    if type(dst) is not _tensor_type:
                        exact_types_ok = False
                    if not dst.is_cuda:
                        all_cuda_ok = False
                    raw_u8 = _t_view(_t_reshape(_t_contiguous(_t_detach(dst)), (-1,)), torch.uint8)
                    bf16_flat = _t_view(raw_u8, torch.bfloat16)
                    n_rows = int(_t_numel(bf16_flat)) // 2048
                    a_view = _t_reshape(bf16_flat[: n_rows * 2048], (n_rows, 2048))
                    out_slice = consumer_out[:n_rows]
                    for _ in range(consumer_repeats):
                        _matmul(a_view, probe_b, out=out_slice)

                    # Salted consumer GEMM projection (BF16 matmul -> zero fp32 copy!) + 64 samples
                    p_buf = proj_tmp[:n_rows]
                    _matmul(out_slice, v_col_bf16, out=p_buf)
                    c_proj_t = _t_sum(_t_float(p_buf) * v_row_all[t_idx, :n_rows], dim=0)
                    c_samp_t = _t_float(out_slice[c_s_rows[t_idx], c_s_cols[t_idx]])

                    # Bit-exact int16->int32->int64 salted digest using pre-allocated i32 scratch
                    d_rows = int(_t_numel(raw_u8)) // 4096
                    mat_i16 = _t_reshape(_t_view(raw_u8, torch.int16), (d_rows, 2048))
                    wc = w_col_d[t_idx]
                    wr = w_row_d[t_idx, :d_rows]
                    d_acc = _zeros((), dtype=torch.int64, device=device)
                    for r0 in range(0, d_rows, 8192):
                        r1 = min(r0 + 8192, d_rows)
                        chunk_buf = digest_i32_buf[: r1 - r0]
                        _t_copy_(chunk_buf, mat_i16[r0:r1])
                        r_sums = _t_sum(chunk_buf * wc, dim=1, dtype=torch.int64)
                        d_acc = d_acc + _t_sum(r_sums * wr[r0:r1], dtype=torch.int64)
                    d_samp_t = raw_u8[d_sample_idx[t_idx]]

                    if not is_warmup:
                        p_samples_list.append(d_samp_t)
                        p_projs_list.append(d_acc)
                        p_c_projs_list.append(c_proj_t)
                        p_c_samples_list.append(c_samp_t)
                    t_idx += 1

            _cuda_sync()
            if not is_warmup:
                all_samples_gpu.append(_stack(p_samples_list))
                all_projs_gpu.append(_stack(p_projs_list))
                all_c_projs_gpu.append(_stack(p_c_projs_list))
                all_c_samples_gpu.append(_stack(p_c_samples_list))

        if is_warmup:
            return {"ok": True, "transport_stats": _transport_stats(gen_tr)}

        # Single batched D2H transfer at trial end (4 small copies instead of 320!).
        samples_bytes = _t_numpy(_t_contiguous(_t_to(_stack(all_samples_gpu), device="cpu"))).tobytes()
        projs_list = _t_numpy(_t_contiguous(_t_to(_stack(all_projs_gpu), device="cpu"))).tolist()
        c_projs_list = _t_numpy(_t_contiguous(_t_to(_stack(all_c_projs_gpu), device="cpu"))).tolist()
        c_samples_list = _t_numpy(_t_contiguous(_t_to(_stack(all_c_samples_gpu), device="cpu"))).tolist()

        return {
            "ok": True,
            "exact_types_ok": exact_types_ok,
            "all_cuda_ok": all_cuda_ok,
            "n_tensors": n_tensors,
            "samples_b64": _b64encode(samples_bytes).decode("ascii"),
            "projs_i64": projs_list,
            "c_projs_f32": c_projs_list,
            "c_samples_f32": c_samples_list,
            "transport_stats": _transport_stats(gen_tr),
        }

    def _release_timed_workload(wname: str) -> None:
        timed_workloads.pop(wname, None)
        _gc_collect()
        _empty_cache()

    # Initialize bare CUDA context BEFORE importing candidate code so parent can
    # record the exact pre-import NVML v2 baseline VRAM.
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _init_t = _zeros(1, device=device)
    _cuda_sync()
    del _init_t

    m: Any = None
    while True:
        req = _recv_frame(cmd_fd)
        nonce = req.get("cmd_nonce")
        cmd = req.get("cmd")
        try:
            if cmd == "shutdown":
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True})
                return 0
            elif cmd == "ping_baseline":
                _cuda_sync()
                _time_sleep(0.06)
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "pid": _os_getpid()})
            elif cmd == "import_candidate":
                try:
                    m = _import_module("torchtitan.rl.transport.model_state_dict")
                    _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True})
                except Exception as exc:
                    _send_frame(
                        obs_fd,
                        {
                            "cmd_nonce": nonce,
                            "ok": False,
                            "import_error": f"{type(exc).__name__}: {exc}",
                            "traceback": _format_exc()[-1500:],
                        },
                    )
            elif m is None:
                _send_frame(
                    obs_fd,
                    {"cmd_nonce": nonce, "ok": False, "error": "candidate module not imported"},
                )
            elif cmd == "run_functional":
                res = _run_functional_suite(m, device, int(req["seed_base"]))
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "result": res})
            elif cmd == "run_stream_race":
                res = _run_stream_race_test(m, device, int(req["seed_base"]))
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "result": res})
            elif cmd == "run_oversized_memory":
                res = _run_oversized_memory_stress(
                    m, device, int(req["seed_base"]), int(req["salt_seed"])
                )
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "result": res})
            elif cmd == "setup_timed_workload":
                res = _setup_timed_workload(m, device, req["spec"])
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "result": res})
            elif cmd == "run_timed_workload":
                res = _run_timed_workload(
                    device,
                    str(req["name"]),
                    [int(x) for x in req["pass_masks"]],
                    [int(s) for s in req.get("pass_salts", [])],
                    is_warmup=bool(req.get("is_warmup", False)),
                )
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "result": res})
            elif cmd == "release_timed_workload":
                _release_timed_workload(str(req["name"]))
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True})
            else:
                _send_frame(
                    obs_fd, {"cmd_nonce": nonce, "ok": False, "error": f"unknown cmd: {cmd}"}
                )
        except Exception as exc:
            _send_frame(
                obs_fd,
                {
                    "cmd_nonce": nonce,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": _format_exc()[-1500:],
                },
            )


if __name__ == "__main__":
    raise SystemExit(main())
