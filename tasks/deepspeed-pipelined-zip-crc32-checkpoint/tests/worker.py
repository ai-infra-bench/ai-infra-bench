#!/usr/bin/env python3
"""Unprivileged observation-only synchronous pipe worker for DeepSpeed ZIP checkpoint verification.

Security properties:
- Runs under uid=65533 (baseline) or uid=65534 (candidate) with `setpriv --no-new-privs`,
  `env -i`, and `python3 -I`.
- Communicates exclusively over parent-owned O_CLOEXEC pipes (command, observation,
  and parent-owned aligned I/O sink + ACK pipes). Holds NO memfd and NO self-reported
  counters (`write_calls`, `aligned_end`, `idle_waits`, `fd_delta`).
- Contains ZERO timing logic, ZERO clocks, ZERO expected digests, and ZERO grading logic.
- All scored timing, ZIP CRC32/data-descriptor validation, independent `torch.load` parity,
  shared-storage alias checking, atomic sink sealing, and live 1 ms OS memory sampling
  happen strictly inside the trusted root parent (`grade.py`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import mmap
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np  # noqa: F401
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import workload_gen as _workload_gen_mod

AIO_BLOCK_SIZE = 1048576
AIO_QUEUE_DEPTH = 8
AIO_INTRA_OP_PARALLELISM = 2
EDGE_PINNED_BYTES = 4 << 20    # 4 MiB real mlocked buffer (< 8 MiB RLIMIT_MEMLOCK) for real O_DIRECT edge suite
TIMED_PINNED_BYTES = 64 << 20  # 64 MiB page-aligned buffer (2 x 32 MiB double buffer) for NVMe-class timed rounds
TIMED_ALIGNMENT = 4096

OP_WRITE = 1
OP_IDLE_WAIT = 2
IO_LANES = 4
_HDR_FMT = "<BQQ"


def _make_runtime():
    """Capture all trusted primitives inside a private closure before importing candidate code."""
    json_dumps = json.dumps
    json_loads = json.loads
    os_fstat = os.fstat
    os_read = os.read
    os_write = os.write
    struct_pack = struct.pack
    torch_save = torch.save
    torch_empty = torch.empty
    torch_frombuffer = torch.frombuffer
    torch_uint8 = torch.uint8
    mmap_mmap = mmap.mmap
    thread_pool_cls = ThreadPoolExecutor
    arena = _workload_gen_mod.WorkloadArena()
    build_edge_objects = _workload_gen_mod.build_edge_objects

    def _write_all(fd: int, data: bytes | memoryview) -> None:
        mv = memoryview(data)
        sent = 0
        total = len(mv)
        while sent < total:
            w = os_write(fd, mv[sent:])
            if w <= 0:
                raise OSError("short write to parent I/O pipe")
            sent += w

    def _read_ack(fd: int) -> bytes:
        ack = os_read(fd, 1)
        if len(ack) != 1:
            raise OSError("EOF waiting for parent I/O sink ACK")
        return ack

    class _PipeAsyncIOHandle:
        """Full-parity async_pwrite handle forwarding aligned windows across 4 O_CLOEXEC pipe lanes
        to the root parent's I/O sink.

        Holds zero counter attributes and zero memfd handles: all write counting, alignment
        bounds, error injection, and idle-wait detection occur strictly in the root parent.
        """

        __slots__ = ("_real_aio", "_io_ws", "_ack_rs", "_align", "_pool", "_futs")

        def __init__(self, real_aio: Any, io_ws: list[int], ack_rs: list[int], alignment: int = TIMED_ALIGNMENT) -> None:
            self._real_aio = real_aio
            self._io_ws = [int(fd) for fd in io_ws]
            self._ack_rs = [int(fd) for fd in ack_rs]
            self._align = int(alignment)
            self._pool = thread_pool_cls(max_workers=len(self._io_ws))
            self._futs: list[Any] = []

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real_aio, name)

        def get_alignment(self) -> int:
            return self._align

        def async_pwrite(self, buffer: torch.Tensor, fd: int, offset: int = 0) -> int:
            if self._futs:
                raise RuntimeError("concurrent async_pwrite while previous op is still in flight")
            if not isinstance(buffer, torch.Tensor) or buffer.device.type != "cpu" or not buffer.is_contiguous():
                raise ValueError("async_pwrite requires contiguous CPU tensor")
            nbytes = int(buffer.numel()) * int(buffer.element_size())
            off0 = int(offset)
            if nbytes == 0 or (nbytes % self._align) != 0 or (off0 % self._align) != 0:
                raise ValueError(f"unaligned async_pwrite: nbytes={nbytes} offset={off0} align={self._align}")
            if (int(buffer.data_ptr()) % self._align) != 0:
                raise ValueError(f"unaligned buffer address: ptr={buffer.data_ptr()} align={self._align}")
            os_fstat(int(fd))
            view = memoryview(buffer.detach().view(torch_uint8).numpy())

            def _send_lane(lane: int, sub: memoryview, stripe_off: int) -> bytes:
                _write_all(self._io_ws[lane], struct_pack(_HDR_FMT, OP_WRITE, stripe_off, len(sub)))
                _write_all(self._io_ws[lane], sub)
                return _read_ack(self._ack_rs[lane])

            n_lanes = len(self._io_ws)
            if nbytes >= (4 << 20) and n_lanes > 1:
                stripe = ((nbytes // n_lanes) // self._align) * self._align
                futs = []
                pos = 0
                for lane in range(n_lanes):
                    end = nbytes if lane == n_lanes - 1 else pos + stripe
                    if end > pos:
                        futs.append(self._pool.submit(_send_lane, lane, view[pos:end], off0 + pos))
                        pos = end
                self._futs = futs
            else:
                self._futs = [self._pool.submit(_send_lane, 0, view, off0)]
            return 0

        def wait(self) -> int:
            if not self._futs:
                _write_all(self._io_ws[0], struct_pack(_HDR_FMT, OP_IDLE_WAIT, 0, 0))
                _read_ack(self._ack_rs[0])
                return 0
            futs = self._futs
            self._futs = []
            acks = [fut.result() for fut in futs]
            if any(a == b"E" for a in acks):
                raise RuntimeError("simulated ENOSPC: No space left on device")
            if all(a == b"K" for a in acks):
                return 1
            raise RuntimeError(f"parent I/O sink rejected write: acks={acks!r}")

        def shutdown(self) -> None:
            if self._futs:
                for fut in self._futs:
                    try:
                        fut.result()
                    except Exception:
                        pass
                self._futs = []
            self._pool.shutdown(wait=True)

    class _SimpleDPConfig:
        rank = 0
        world_size = 1
        global_rank = 0

    class _SimpleEngineConfig:
        def __init__(self, pinned_bytes: int) -> None:
            self.checkpoint_config = {
                "checkpoint_serialization": True,
                "writer": {
                    "type": "FAST",
                    "io_buffer_size": pinned_bytes,
                    "io_buffer_double": True,
                    "io_multiplier": 1,
                    "show_statistics": False,
                },
            }
            self.aio_config = {
                "block_size": AIO_BLOCK_SIZE,
                "queue_depth": AIO_QUEUE_DEPTH,
                "single_submit": False,
                "overlap_events": False,
                "intra_op_parallelism": AIO_INTRA_OP_PARALLELISM,
                "use_gds": False,
            }

    def write_frame(obs_file: Any, payload: dict[str, Any]) -> None:
        line = json_dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        obs_file.write(line.encode("utf-8"))
        obs_file.flush()

    def read_frame(cmd_file: Any, buf_holder: list[bytes]) -> dict[str, Any] | None:
        while b"\n" not in buf_holder[0]:
            chunk = cmd_file.read(65536)
            if not chunk:
                return None
            buf_holder[0] += chunk
        raw_line, buf_holder[0] = buf_holder[0].split(b"\n", 1)
        if not raw_line:
            return read_frame(cmd_file, buf_holder)
        return json_loads(raw_line.decode("utf-8"))

    def run_timed_save(
        *,
        mode: str,
        timed_handle: _PipeAsyncIOHandle,
        timed_pinned: torch.Tensor,
        fast_writer_cls: Any,
        fast_config_cls: Any,
        workload_name: str,
        seed_hex: str,
        out_path: str,
    ) -> dict[str, Any]:
        state = arena.build(workload_name, seed_hex)
        cfg = fast_config_cls(dnvme_handle=timed_handle, pinned_tensor=timed_pinned, double_buffer=True)
        writer = fast_writer_cls(file_path=out_path, config=cfg)
        if mode == "baseline":
            torch_save(obj=state, f=writer, _use_new_zipfile_serialization=True)
        else:
            writer.save(state, use_zipfile=True)
        writer.close()
        return {"path": out_path}

    def run_edge_suite(
        *,
        aio: Any,
        pinned: torch.Tensor,
        fast_writer_cls: Any,
        fast_config_cls: Any,
        py_writer_cls: Any,
        mock_writer_cls: Any,
        engine_cls: Any,
        writer_factory_cls: Any,
        seed_hex: str,
        work_dir: Path,
        cmd_in: Any,
        obs_out: Any,
        buf_holder: list[bytes],
    ) -> dict[str, Any]:
        objs = build_edge_objects(seed_hex)
        written_files: dict[str, str] = {}

        # 1. Mixed dtypes, views, shared storage (including zero-offset alias), non-contiguous, empty, nested
        p_mixed = str(work_dir / "edge_mixed.pt")
        w = fast_writer_cls(file_path=p_mixed, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["mixed_dict"], use_zipfile=True)
        # Pause BEFORE close() so parent freezes worker and verifies bytes are already complete on disk!
        write_frame(obs_out, {"event": "edge_before_close", "path": p_mixed})
        ack = read_frame(cmd_in, buf_holder)
        if ack is None or ack.get("cmd") != "continue_close":
            raise RuntimeError(f"unexpected ack during edge_before_close: {ack!r}")
        w.close()
        written_files["mixed_dict"] = p_mixed

        # 2. Many small tensors (120 records)
        p_small = str(work_dir / "edge_many_small.pt")
        w = fast_writer_cls(file_path=p_small, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["many_small"], use_zipfile=True)
        w.close()
        written_files["many_small"] = p_small

        # 3. Plain non-tensor metadata dict
        p_plain = str(work_dir / "edge_plain_meta.pt")
        w = fast_writer_cls(file_path=p_plain, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["plain_meta"], use_zipfile=True)
        w.close()
        written_files["plain_meta"] = p_plain

        # 4. Nested __reduce__ invoking torch.save
        p_nested = str(work_dir / "edge_nested_save.pt")
        w = fast_writer_cls(file_path=p_nested, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["nested_save_obj"], use_zipfile=True)
        w.close()
        written_files["nested_save_obj"] = p_nested

        # 5. Single-buffer mode (double_buffer=False) with small pinned slice (8 * alignment)
        small_pinned = pinned.narrow(0, 0, 8 * int(aio.get_alignment()))
        p_single = str(work_dir / "edge_single_buf.pt")
        w = fast_writer_cls(file_path=p_single, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=small_pinned, double_buffer=False))
        w.save(objs["single_buf_obj"], use_zipfile=True)
        w.close()
        written_files["single_buf_obj"] = p_single

        # 6. Overwriting an existing longer file must truncate trailing bytes
        p_trunc = str(work_dir / "edge_trunc.pt")
        with open(p_trunc, "wb") as f:
            f.write(b"\xAA" * (1 << 20))
        w = fast_writer_cls(file_path=p_trunc, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["trunc_obj"], use_zipfile=True)
        w.close()
        written_files["trunc_obj"] = p_trunc

        # 7. Legacy fallback (use_zipfile=False)
        p_legacy = str(work_dir / "edge_legacy.pt")
        w = fast_writer_cls(file_path=p_legacy, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["trunc_obj"], use_zipfile=False)
        w.close()
        written_files["legacy_obj"] = p_legacy

        # 8. Stream compatibility: torch.save(obj, writer)
        p_stream = str(work_dir / "edge_stream.pt")
        w = fast_writer_cls(file_path=p_stream, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        torch_save(obj=objs["trunc_obj"], f=w, _use_new_zipfile_serialization=True)
        w.close()
        written_files["stream_obj"] = p_stream

        # 9. BaseFileWriter.save via PyFileWriter and MockFileWriter
        p_py = str(work_dir / "edge_py_writer.pt")
        pw = py_writer_cls(p_py)
        pw.save(objs["trunc_obj"], use_zipfile=True)
        pw.close()
        written_files["py_writer_obj"] = p_py

        p_mock = str(work_dir / "edge_mock_writer.pt")
        mw = mock_writer_cls(p_mock)
        mw.save(objs["trunc_obj"], use_zipfile=True)
        mw.close()
        written_files["mock_writer_path"] = p_mock

        # 10. FastCheckpointEngine.save integration (CPU-compatible aio setup without CUDA pin_memory)
        orig_setup = writer_factory_cls._setup_for_aio

        def _cpu_setup_for_aio(self_factory: Any, aio_config: Any) -> None:
            del aio_config
            self_factory._io_buffer = pinned
            self_factory._dnvme_handle = aio

        writer_factory_cls._setup_for_aio = _cpu_setup_for_aio
        try:
            p_eng = str(work_dir / "edge_engine.pt")
            eng = engine_cls(_SimpleEngineConfig(EDGE_PINNED_BYTES), _SimpleDPConfig(), optimize_dp_state=False)
            eng.save(objs["engine_obj"], p_eng)
            written_files["engine_obj"] = p_eng
        finally:
            writer_factory_cls._setup_for_aio = orig_setup

        # 11. save() after write() must raise RuntimeError and NOT overwrite the file with a ZIP
        p_after = str(work_dir / "edge_after_write.pt")
        align = int(aio.get_alignment())
        w = fast_writer_cls(file_path=p_after, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.write(b"x" * align)
        raised_after_write = False
        try:
            w.save(objs["trunc_obj"], use_zipfile=True)
        except RuntimeError:
            raised_after_write = True
        finally:
            w.close()
        if not raised_after_write:
            raise RuntimeError("FastFileWriter.save() after write() failed to raise RuntimeError")
        written_files["after_write_path"] = p_after

        # 12. Anti-memoization: distinct payloads with same structure and in-place mutation
        p_ma = str(work_dir / "edge_memo_a.pt")
        w = fast_writer_cls(file_path=p_ma, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["memo_a"], use_zipfile=True)
        w.close()
        written_files["memo_a"] = p_ma

        p_mb = str(work_dir / "edge_memo_b.pt")
        w = fast_writer_cls(file_path=p_mb, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(objs["memo_b"], use_zipfile=True)
        w.close()
        written_files["memo_b"] = p_mb

        mut_obj = {"x": objs["memo_a"]["x"].clone()}
        p_mut1 = str(work_dir / "edge_mut_1.pt")
        w = fast_writer_cls(file_path=p_mut1, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(mut_obj, use_zipfile=True)
        w.close()
        written_files["mut_1"] = p_mut1

        mut_obj["x"].view(torch_uint8).bitwise_xor_(0x5A)
        p_mut2 = str(work_dir / "edge_mut_2.pt")
        w = fast_writer_cls(file_path=p_mut2, config=fast_config_cls(dnvme_handle=aio, pinned_tensor=pinned, double_buffer=True))
        w.save(mut_obj, use_zipfile=True)
        w.close()
        written_files["mut_2"] = p_mut2

        return {"written_files": written_files, "alignment": align}

    def run_edge_fail_write(
        *,
        timed_handle: _PipeAsyncIOHandle,
        pinned: torch.Tensor,
        fast_writer_cls: Any,
        fast_config_cls: Any,
        seed_hex: str,
        work_dir: Path,
    ) -> dict[str, Any]:
        """Exercise DeepNVMe error propagation against parent-armed error injection on timed_handle."""
        objs = build_edge_objects(seed_hex)
        # Use a small 8 * alignment pinned slice so single_buf_obj (~3.5 MiB) triggers multiple async_pwrite calls.
        small_pinned = pinned.narrow(0, 0, 8 * TIMED_ALIGNMENT)
        p_fail = str(work_dir / "edge_fail_write.pt")
        w = fast_writer_cls(
            file_path=p_fail,
            config=fast_config_cls(dnvme_handle=timed_handle, pinned_tensor=small_pinned, double_buffer=True),
        )
        propagated = False
        try:
            w.save(objs["single_buf_obj"], use_zipfile=True)
        except RuntimeError:
            propagated = True
        finally:
            try:
                w.close()
            except Exception:
                pass
        return {"propagated": propagated, "path": p_fail}

    return (
        write_frame,
        read_frame,
        run_timed_save,
        run_edge_suite,
        run_edge_fail_write,
        _PipeAsyncIOHandle,
        torch_empty,
        torch_frombuffer,
        torch_uint8,
        mmap_mmap,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("baseline", "candidate"))
    parser.add_argument("--session-nonce", required=True)
    parser.add_argument("--cmd-fd", required=True, type=int)
    parser.add_argument("--obs-fd", required=True, type=int)
    parser.add_argument("--io-w-fds", required=True)
    parser.add_argument("--io-ack-r-fds", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()
    io_w_fds = [int(x) for x in args.io_w_fds.split(",")]
    io_ack_r_fds = [int(x) for x in args.io_ack_r_fds.split(",")]

    (
        write_frame,
        read_frame,
        run_timed_save,
        run_edge_suite,
        run_edge_fail_write,
        pipe_handle_cls,
        torch_empty,
        torch_frombuffer,
        torch_uint8,
        mmap_mmap,
    ) = _make_runtime()

    # Remove workload_gen from sys.modules and module globals before importing candidate code.
    sys.modules.pop("workload_gen", None)
    globals().pop("_workload_gen_mod", None)

    from deepspeed.ops.op_builder import AsyncIOBuilder
    import deepspeed.io.fast_file_writer as ffw_mod
    from deepspeed.io.py_file_writer import PyFileWriter
    from deepspeed.io.mock_file_writer import MockFileWriter
    from deepspeed.runtime.checkpoint_engine.fast_checkpoint_engine import FastCheckpointEngine
    from deepspeed.runtime.model_checkpointing.writer_factory import CheckpointWriterFactory

    if args.mode == "baseline":
        class _BaselineUnusedUtils:
            def load(self) -> Any:
                class _Stub:
                    cast_to_byte_tensor = None
                return _Stub()
        ffw_mod.UtilsBuilder = _BaselineUnusedUtils

    fast_writer_cls = ffw_mod.FastFileWriter
    fast_config_cls = ffw_mod.FastFileWriterConfig

    aio_mod = AsyncIOBuilder().load(verbose=False)
    aio = aio_mod.aio_handle(
        block_size=AIO_BLOCK_SIZE,
        queue_depth=AIO_QUEUE_DEPTH,
        single_submit=False,
        overlap_events=False,
        intra_op_parallelism=AIO_INTRA_OP_PARALLELISM,
    )
    edge_pinned = aio.new_cpu_locked_tensor(EDGE_PINNED_BYTES, torch_empty(0, dtype=torch_uint8))

    # Page-aligned 64 MiB host staging buffer (2 x 32 MiB double-buffer windows) for timed rounds.
    timed_mm = mmap_mmap(-1, TIMED_PINNED_BYTES)
    timed_pinned = torch_frombuffer(timed_mm, dtype=torch_uint8)
    timed_handle = pipe_handle_cls(aio, io_w_fds, io_ack_r_fds, TIMED_ALIGNMENT)

    work_dir = Path(args.work_dir)
    buf_holder = [b""]

    try:
        with os.fdopen(args.cmd_fd, "rb", buffering=0) as cmd_in, os.fdopen(args.obs_fd, "wb", buffering=0) as obs_out:
            write_frame(obs_out, {"event": "ready", "session_nonce": args.session_nonce})

            while True:
                req = read_frame(cmd_in, buf_holder)
                if req is None:
                    return 0
                cmd = req.get("cmd")
                step_nonce = str(req.get("step_nonce", ""))

                if cmd == "quit":
                    write_frame(obs_out, {"event": "bye", "step_nonce": step_nonce})
                    return 0

                if cmd == "edge":
                    edge_obs = run_edge_suite(
                        aio=aio,
                        pinned=edge_pinned,
                        fast_writer_cls=fast_writer_cls,
                        fast_config_cls=fast_config_cls,
                        py_writer_cls=PyFileWriter,
                        mock_writer_cls=MockFileWriter,
                        engine_cls=FastCheckpointEngine,
                        writer_factory_cls=CheckpointWriterFactory,
                        seed_hex=str(req["seed_hex"]),
                        work_dir=work_dir,
                        cmd_in=cmd_in,
                        obs_out=obs_out,
                        buf_holder=buf_holder,
                    )
                    write_frame(
                        obs_out,
                        {"event": "edge_done", "step_nonce": step_nonce, "edge": edge_obs},
                    )
                    gc.collect()
                elif cmd == "edge_fail_write":
                    fail_obs = run_edge_fail_write(
                        timed_handle=timed_handle,
                        pinned=timed_pinned,
                        fast_writer_cls=fast_writer_cls,
                        fast_config_cls=fast_config_cls,
                        seed_hex=str(req["seed_hex"]),
                        work_dir=work_dir,
                    )
                    write_frame(
                        obs_out,
                        {"event": "edge_fail_write_done", "step_nonce": step_nonce, **fail_obs},
                    )
                elif cmd == "save_workload":
                    out_path = str(work_dir / f"{args.mode}_{step_nonce}.pt")
                    obs = run_timed_save(
                        mode=args.mode,
                        timed_handle=timed_handle,
                        timed_pinned=timed_pinned,
                        fast_writer_cls=fast_writer_cls,
                        fast_config_cls=fast_config_cls,
                        workload_name=str(req["workload"]),
                        seed_hex=str(req["seed_hex"]),
                        out_path=out_path,
                    )
                    write_frame(
                        obs_out,
                        {"event": "save_done", "step_nonce": step_nonce, **obs},
                    )
                else:
                    raise ValueError(f"unsupported worker command: {cmd!r}")
    finally:
        timed_handle.shutdown()
        for fd in (*io_w_fds, *io_ack_r_fds):
            try:
                os.close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
