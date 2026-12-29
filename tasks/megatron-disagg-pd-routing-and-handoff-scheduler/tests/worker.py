#!/usr/bin/env python3
"""Unprivileged interactive worker for megatron-disagg-pd-routing-and-handoff-scheduler.

Communicates strictly over inherited O_CLOEXEC JSONL pipes (--proto-in-fd and
--proto-out-fd) with the trusted root parent. Never receives future arrivals or
true decode durations; processes exactly one discrete tick at a time using real
DisaggCoordinatorRuntime, DisaggCoordinatorScheduler, and select_engine from
the read-only candidate/baseline snapshot.
"""

from __future__ import annotations

import argparse
import base64
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

# Save trusted stdlib primitives BEFORE importing numpy or any candidate code.
_ORIG_PERF_COUNTER = time.perf_counter
_ORIG_JSON_DUMPS = json.dumps
_ORIG_JSON_LOADS = json.loads
_ORIG_OS_READ = os.read
_ORIG_OS_WRITE = os.write
_ORIG_OS_CLOSE = os.close
_ORIG_B64ENCODE = base64.b64encode
_ORIG_B64DECODE = base64.b64decode
_ORIG_LIST = list
_ORIG_DICT = dict
_ORIG_INT = int
_ORIG_FLOAT = float
_ORIG_STR = str
_ORIG_BYTES = bytes


class _PipeChannel:
    """Minimal raw-fd JSONL channel using pre-saved stdlib bindings."""

    def __init__(self, in_fd: int, out_fd: int) -> None:
        self._in_fd = _ORIG_INT(in_fd)
        self._out_fd = _ORIG_INT(out_fd)
        self._buf = bytearray()

    def recv(self) -> dict[str, Any] | None:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw = _ORIG_BYTES(self._buf[:nl])
                del self._buf[: nl + 1]
                if not raw.strip():
                    raise RuntimeError("empty protocol line from parent")
                return _ORIG_JSON_LOADS(raw.decode("utf-8"))
            chunk = _ORIG_OS_READ(self._in_fd, 65536)
            if not chunk:
                return None
            self._buf.extend(chunk)

    def send(self, message: dict[str, Any]) -> None:
        data = (_ORIG_JSON_DUMPS(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = _ORIG_OS_WRITE(self._out_fd, view[written:])
            if n <= 0:
                raise OSError("short write to protocol pipe")
            written += n

    def close(self) -> None:
        for fd in (self._in_fd, self._out_fd):
            if fd >= 0:
                try:
                    _ORIG_OS_CLOSE(fd)
                except OSError:
                    pass
        self._in_fd = -1
        self._out_fd = -1


def _install_msgpack_shim() -> None:
    """Provide a lossless stdlib msgpack shim when msgpack is absent in the CPU image."""
    if "msgpack" in sys.modules:
        return
    try:
        import msgpack  # noqa: F401
        return
    except ImportError:
        pass

    mod = types.ModuleType("msgpack")

    def _encode(obj: Any) -> Any:
        if isinstance(obj, (bytes, bytearray)):
            return {"__bytes_b64__": _ORIG_B64ENCODE(bytes(obj)).decode("ascii")}
        if isinstance(obj, (list, tuple)):
            return [_encode(item) for item in obj]
        if isinstance(obj, dict):
            return {str(k): _encode(v) for k, v in obj.items()}
        return obj

    def _decode(obj: Any) -> Any:
        if isinstance(obj, dict):
            if len(obj) == 1 and "__bytes_b64__" in obj:
                return _ORIG_B64DECODE(obj["__bytes_b64__"].encode("ascii"))
            return {k: _decode(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_decode(item) for item in obj]
        return obj

    def packb(obj: Any, use_bin_type: bool = True, **kwargs: Any) -> bytes:
        del use_bin_type, kwargs
        return _ORIG_JSON_DUMPS(_encode(obj), separators=(",", ":")).encode("utf-8")

    def unpackb(data: bytes, raw: bool = False, **kwargs: Any) -> Any:
        del raw, kwargs
        return _decode(_ORIG_JSON_LOADS(data.decode("utf-8")))

    mod.packb = packb  # type: ignore[attr-defined]
    mod.unpackb = unpackb  # type: ignore[attr-defined]
    sys.modules["msgpack"] = mod


def _install_megatron_redirect(snapshot_dir: Path) -> None:
    """Force megatron.core.inference* imports strictly from snapshot_dir/megatron."""
    root = (snapshot_dir / "megatron").resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"missing megatron snapshot at {root}")

    for name in _ORIG_LIST(sys.modules):
        if name == "megatron" or name.startswith("megatron."):
            del sys.modules[name]

    namespace_pkgs = {
        "megatron",
        "megatron.core",
        "megatron.core.inference",
        "megatron.core.inference.disaggregation",
    }

    class _SnapshotFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            del path, target
            if fullname in namespace_pkgs:
                pkg_dir = root.joinpath(*fullname.split(".")[1:])
                if not pkg_dir.is_dir():
                    return None
                spec = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
                spec.submodule_search_locations = [str(pkg_dir)]
                return spec
            if fullname.startswith("megatron.core.inference."):
                rel = Path(*fullname.split(".")[1:])
                py_file = root / rel.with_suffix(".py")
                if py_file.is_file():
                    return importlib.util.spec_from_file_location(fullname, py_file)
                pkg_init = root / rel / "__init__.py"
                if pkg_init.is_file():
                    return importlib.util.spec_from_file_location(
                        fullname,
                        pkg_init,
                        submodule_search_locations=[str(root / rel)],
                    )
            return None

    sys.meta_path.insert(0, _SnapshotFinder())


def _make_engine_metadata(spec: dict[str, Any], *, is_prefill: bool) -> list[dict[str, Any]]:
    entry: dict[str, Any] = {
        "tokens_per_block": 16,
        "element_size": 2,
        "head_dim": 64,
        "num_layers_global": 4,
        "num_kv_heads_global": 4,
        "ssm": {
            "mamba": {
                "element_size": 2,
                "ssm_layout": {
                    "dims": {"h": 8},
                    "layer_start": 0,
                    "num_layers": 2,
                },
            }
        },
        "request_capacity": _ORIG_INT(spec["req_cap"]),
        "ssm_slot_capacity": _ORIG_INT(spec["ssm_cap"]),
    }
    if is_prefill:
        entry["ssm_handoff_max_slots"] = _ORIG_INT(spec["max_slots"])
    return [entry]


class _CoordinatorAdapter:
    """Faithful minimal adapter matching upstream DisaggCoordinatorRuntime expectations."""

    def __init__(self, headers_mod: Any, routing_alpha: float, on_event: Any, np_mod: Any, msgpack_mod: Any) -> None:
        self._headers = headers_mod.Headers
        self._np = np_mod
        self._msgpack = msgpack_mod
        self.prefix_caching_routing_alpha = _ORIG_FLOAT(routing_alpha)
        self.identities_of_data_parallel_ranks: list[bytes] = []
        self.identity_to_rank_index: dict[bytes, int] = {}
        self.request_id_to_client_id: dict[int, bytes] = {}
        self.request_id_to_client_request_id: dict[int, int] = {}
        self._hash_table: dict[int, set[int]] = {}
        self._on_event = on_event
        self.runtime: Any = None

    def _register_rank_identity(self, identity: bytes) -> None:
        if identity in self.identity_to_rank_index:
            return
        self.identity_to_rank_index[identity] = len(self.identity_to_rank_index)

    def _update_rank_hashes(self, identity: bytes, block_hashes: list[int]) -> None:
        idx = self.identity_to_rank_index.get(identity)
        if idx is None:
            return
        for h in block_hashes:
            self._hash_table.setdefault(h, set()).add(idx)

    def get_routing_affinity(
        self,
        identities: list[bytes],
        counts: Any,
        block_hashes: list[int],
    ) -> Any:
        del counts
        if not block_hashes:
            return None
        n = len(identities)
        np = self._np
        depth = np.zeros(n, dtype=np.float64)
        alive = np.ones(n, dtype=bool)
        idx_map = [self.identity_to_rank_index[eid] for eid in identities]
        for h in block_hashes:
            row = self._hash_table.get(h)
            if not row:
                break
            present = np.fromiter((idx in row for idx in idx_map), dtype=bool, count=n)
            alive &= present
            if not alive.any():
                break
            depth += alive
        if not depth.any():
            return None
        return depth / _ORIG_FLOAT(len(block_hashes))

    def _send_to_engine(
        self,
        identity: bytes,
        frames: list[bytes],
        *,
        remove_unreachable: bool = True,
    ) -> bool:
        del remove_unreachable
        meta = self._msgpack.unpackb(frames[0], raw=False)
        hdr = _ORIG_INT(meta[0])
        req_id = _ORIG_INT(meta[1])
        self._on_event(hdr, identity, req_id)
        return True

    def _send_to_client(self, frames: list[bytes]) -> bool:
        meta = self._msgpack.unpackb(frames[1], raw=False)
        hdr = _ORIG_INT(meta[0])
        req_id = _ORIG_INT(meta[1]) if len(meta) > 1 else -1
        self._on_event(hdr, b"", req_id)
        return True

    def _forget_client_request(self, request_id: int) -> None:
        self.request_id_to_client_id.pop(request_id, None)
        self.request_id_to_client_request_id.pop(request_id, None)

    def _remove_engine(self, identity: bytes) -> None:
        if self.runtime is not None:
            self.runtime.remove_engine(identity)


def _run_probes(routing_mod: Any, sched_mod: Any, np_mod: Any) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    select_engine = routing_mod.select_engine
    Scheduler = sched_mod.DisaggCoordinatorScheduler

    def _record(name: str, ok: bool, detail: str = "") -> None:
        results[name] = {"ok": bool(ok), "detail": _ORIG_STR(detail)}

    # 1. Empty pool raises RuntimeError.
    try:
        select_engine([], np_mod.array([], dtype=np_mod.int64))
        _record("select_engine_empty_pool", False, "expected RuntimeError")
    except RuntimeError:
        _record("select_engine_empty_pool", True)
    except Exception as exc:
        _record("select_engine_empty_pool", False, f"unexpected {type(exc).__name__}: {exc}")

    # 2. Tie-break order preserved and inputs not mutated.
    try:
        ids = [b"E0", b"E1", b"E2"]
        loads = np_mod.array([2, 2, 2], dtype=np_mod.int64)
        aff = np_mod.array([0.5, 0.5, 0.5], dtype=np_mod.float64)
        avail = np_mod.array([0.5, 0.5, 0.5], dtype=np_mod.float64)
        loads_before = loads.copy()
        aff_before = aff.copy()
        avail_before = avail.copy()
        picked = select_engine(
            ids,
            loads,
            affinity_scores=aff,
            available_fractions=avail,
            routing_alpha=1.0,
        )
        ok = (
            picked == b"E0"
            and np_mod.array_equal(loads, loads_before)
            and np_mod.array_equal(aff, aff_before)
            and np_mod.array_equal(avail, avail_before)
        )
        _record("select_engine_tie_break_and_no_mutation", ok, f"picked={picked!r}")
    except Exception as exc:
        _record("select_engine_tie_break_and_no_mutation", False, f"{type(exc).__name__}: {exc}")

    # 3. Without affinity_scores, prefer highest available_fractions.
    try:
        ids = [b"E0", b"E1", b"E2"]
        loads = np_mod.array([1, 1, 1], dtype=np_mod.int64)
        avail = np_mod.array([0.1, 0.9, 0.4], dtype=np_mod.float64)
        picked = select_engine(ids, loads, available_fractions=avail, routing_alpha=0.5)
        _record("select_engine_no_affinity_avail_frac", picked == b"E1", f"picked={picked!r}")
    except Exception as exc:
        _record("select_engine_no_affinity_avail_frac", False, f"{type(exc).__name__}: {exc}")

    # 4. register_engine / duplicate / remove_engine.
    try:
        s = Scheduler()
        meta_p = _make_engine_metadata({"req_cap": 3, "ssm_cap": 6, "max_slots": 4}, is_prefill=True)
        cap = s.register_engine(b"P0", "prefill", meta_p)
        dup_raised = False
        try:
            s.register_engine(b"P0", "prefill", meta_p)
        except ValueError:
            dup_raised = True
        s.remove_engine(b"P0")
        ok = (cap == 6) and dup_raised and (s.capacity(b"P0") is None)
        _record("scheduler_register_and_remove", ok, f"cap={cap} dup={dup_raised}")
    except Exception as exc:
        _record("scheduler_register_and_remove", False, f"{type(exc).__name__}: {exc}")

    # 5. can_ever_fit.
    try:
        s = Scheduler()
        s.register_engine(
            b"P0",
            "prefill",
            _make_engine_metadata({"req_cap": 2, "ssm_cap": 4, "max_slots": 4}, is_prefill=True),
        )
        ok = s.can_ever_fit(b"P0", 4) and (not s.can_ever_fit(b"P0", 5))
        _record("scheduler_can_ever_fit", ok)
    except Exception as exc:
        _record("scheduler_can_ever_fit", False, f"{type(exc).__name__}: {exc}")

    # 6. Negative slot_cost raises ValueError.
    try:
        s = Scheduler()
        s.register_engine(
            b"P0",
            "prefill",
            _make_engine_metadata({"req_cap": 2, "ssm_cap": 4, "max_slots": 4}, is_prefill=True),
        )
        p_raised = False
        try:
            s.try_reserve_prefill(b"P0", 1, -1)
        except ValueError:
            p_raised = True
        s.register_engine(
            b"D0",
            "decode",
            _make_engine_metadata({"req_cap": 2, "ssm_cap": 2}, is_prefill=False),
        )
        d_raised = False
        try:
            s.try_reserve(b"D0", 2, -1)
        except ValueError:
            d_raised = True
        _record("scheduler_negative_slot_cost", p_raised and d_raised)
    except Exception as exc:
        _record("scheduler_negative_slot_cost", False, f"{type(exc).__name__}: {exc}")

    # 7. Release accounting (prefill & decode) and double-release safety.
    try:
        s = Scheduler()
        s.register_engine(
            b"P0",
            "prefill",
            _make_engine_metadata({"req_cap": 2, "ssm_cap": 6, "max_slots": 4}, is_prefill=True),
        )
        r1 = s.try_reserve_prefill(b"P0", 10, 2)
        r2 = s.try_reserve_prefill(b"P0", 11, 4)
        r3 = s.try_reserve_prefill(b"P0", 12, 1)
        rel1 = s.release_prefill(10)
        rel1_again = s.release_prefill(10)
        rel2 = s.release_prefill(11)
        ok = (
            r1 is True
            and r2 is True
            and r3 is False
            and rel1 == b"P0"
            and rel1_again is None
            and rel2 == b"P0"
            and s.prefill_load(b"P0") == (0, 0, 0)
        )
        _record("scheduler_release_accounting", ok)
    except Exception as exc:
        _record("scheduler_release_accounting", False, f"{type(exc).__name__}: {exc}")

    # 8. Duplicate active reservation raises RuntimeError.
    try:
        s = Scheduler()
        s.register_engine(
            b"P0",
            "prefill",
            _make_engine_metadata({"req_cap": 4, "ssm_cap": 8, "max_slots": 4}, is_prefill=True),
        )
        s.try_reserve_prefill(b"P0", 99, 1)
        dup_exc = False
        try:
            s.try_reserve_prefill(b"P0", 99, 1)
        except RuntimeError:
            dup_exc = True
        _record("scheduler_duplicate_reservation", dup_exc)
    except Exception as exc:
        _record("scheduler_duplicate_reservation", False, f"{type(exc).__name__}: {exc}")

    return results


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proto-in-fd", type=int, required=True)
    parser.add_argument("--proto-out-fd", type=int, required=True)
    args = parser.parse_args()

    ch = _PipeChannel(args.proto_in_fd, args.proto_out_fd)
    try:
        snapshot_dir = Path(sys.path[-1]).resolve()
        _install_msgpack_shim()
        _install_megatron_redirect(snapshot_dir)

        import msgpack
        import numpy as np
        import megatron.core.inference.headers as headers_mod
        import megatron.core.inference.routing as routing_mod
        import megatron.core.inference.disaggregation.coordinator_scheduler as sched_mod
        import megatron.core.inference.disaggregation.coordinator_runtime as runtime_mod

        H = headers_mod.Headers
        ch.send({"op": "ready"})

        coord: _CoordinatorAdapter | None = None
        runtime: Any = None
        pending_kv_ready: list[tuple[bytes, int]] = []
        tick_events: list[dict[str, Any]] = []
        req_decode_cost: dict[int, int] = {}

        def on_event(hdr: int, identity: bytes, req_id: int) -> None:
            eid_str = identity.decode("utf-8", errors="replace")
            if hdr == H.SUBMIT_REQUEST.value:
                tick_events.append({"kind": "prefill_admit", "req_id": req_id, "engine": eid_str})
            elif hdr == H.SUBMIT_REQUEST_WITH_KV.value:
                tick_events.append({"kind": "decode_admit", "req_id": req_id, "engine": eid_str})
                pending_kv_ready.append((identity, req_id))
            elif hdr == H.RELEASE_KV.value:
                tick_events.append({"kind": "prefill_release", "req_id": req_id, "engine": eid_str})
            elif hdr == H.REQUEST_ERROR.value:
                tick_events.append({"kind": "request_error", "req_id": req_id, "engine": eid_str})
            elif hdr == H.REQUEST_ABORTED.value:
                tick_events.append({"kind": "request_aborted", "req_id": req_id, "engine": eid_str})

        def flush_kv_ready() -> None:
            assert runtime is not None
            while pending_kv_ready:
                did, rid = pending_kv_ready.pop(0)
                runtime.handle_kv_transfer_ready(did, rid, 0)
                runtime.handle_kv_read_done(did, rid)

        while True:
            msg = ch.recv()
            if msg is None:
                break
            op = msg.get("op")
            if op == "probes":
                probe_res = _run_probes(routing_mod, sched_mod, np)
                ch.send({"op": "probes_result", "probes": probe_res})
            elif op == "start_trace":
                pending_kv_ready.clear()
                tick_events.clear()
                req_decode_cost.clear()
                coord = _CoordinatorAdapter(
                    headers_mod,
                    _ORIG_FLOAT(msg["routing_alpha"]),
                    on_event,
                    np,
                    msgpack,
                )
                runtime = runtime_mod.DisaggCoordinatorRuntime(coord)
                coord.runtime = runtime
                for spec in msg["prefill"]:
                    runtime.register_engine(
                        spec["id"].encode("utf-8"),
                        "prefill",
                        "nccl",
                        _make_engine_metadata(spec, is_prefill=True),
                    )
                for spec in msg["decode"]:
                    runtime.register_engine(
                        spec["id"].encode("utf-8"),
                        "decode",
                        "nccl",
                        _make_engine_metadata(spec, is_prefill=False),
                    )
                ch.send({"op": "trace_started"})
            elif op == "step":
                assert coord is not None and runtime is not None
                tick_events.clear()
                t0 = _ORIG_PERF_COUNTER()

                for rid in msg["decode_done"]:
                    runtime.handle_decode_done(_ORIG_INT(rid))
                    flush_kv_ready()

                for rid in msg["prefill_done"]:
                    rid_int = _ORIG_INT(rid)
                    d_cost = req_decode_cost.get(rid_int, 1)
                    handoff = {
                        "kv_meta": {"ssm": {"slots": d_cost} if d_cost > 0 else {}},
                        "block_ids": [0],
                    }
                    runtime.handle_prefill_done(
                        rid_int,
                        {
                            "status": "COMPLETED",
                            "disaggregated_params": handoff,
                            "prompt_frame": b"\x00",
                            "offload_frame": b"\x00",
                        },
                    )
                    flush_kv_ready()

                for arr in msg["arrivals"]:
                    rid_int = _ORIG_INT(arr["request_id"])
                    coord.request_id_to_client_id[rid_int] = b"client"
                    coord.request_id_to_client_request_id[rid_int] = rid_int
                    req_decode_cost[rid_int] = _ORIG_INT(arr["decode_slot_cost"])
                    sp = {
                        "prefill_slot_cost": _ORIG_INT(arr["prefill_slot_cost"]),
                        "decode_slot_cost": _ORIG_INT(arr["decode_slot_cost"]),
                        "prompt_len": _ORIG_INT(arr["prompt_len"]),
                        "ttft_slo": _ORIG_INT(arr["ttft_slo"]),
                    }
                    runtime.route_submit(
                        rid_int,
                        b"\x00",
                        sp,
                        [_ORIG_INT(h) for h in arr["block_hashes"]],
                        b"\x00",
                    )
                    flush_kv_ready()

                decision_ms = (_ORIG_PERF_COUNTER() - t0) * 1000.0
                ch.send({
                    "op": "step_result",
                    "tick": _ORIG_INT(msg["tick"]),
                    "events": _ORIG_LIST(tick_events),
                    "decision_ms": _ORIG_FLOAT(decision_ms),
                })
            elif op == "end_trace":
                coord = None
                runtime = None
                pending_kv_ready.clear()
                tick_events.clear()
                req_decode_cost.clear()
                ch.send({"op": "trace_ended"})
            elif op == "done":
                ch.send({"op": "bye"})
                break
            else:
                raise RuntimeError(f"unknown worker op: {op!r}")
    finally:
        ch.close()


if __name__ == "__main__":
    _main()
