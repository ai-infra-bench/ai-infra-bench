#!/usr/bin/env python3
"""Unprivileged interactive worker for megatron-disagg-pd-routing-and-handoff-scheduler.

Communicates strictly over inherited O_CLOEXEC JSONL pipes (--proto-in-fd and
--proto-out-fd) with the trusted root parent. Never receives future arrivals or
true decode durations; processes exactly one discrete tick at a time using real
DisaggCoordinatorRuntime, DisaggCoordinatorScheduler, and select_engine from
the read-only candidate/baseline snapshot. All trusted stdlib primitives are
captured as local closures inside _main() before any candidate code is imported.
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


def _main() -> None:
    # Capture trusted stdlib bindings inside local closures BEFORE importing
    # numpy or any candidate code so __main__ exposes zero mutable _ORIG_* globals.
    orig_perf_counter = time.perf_counter
    orig_json_dumps = json.dumps
    orig_json_loads = json.loads
    orig_os_read = os.read
    orig_os_write = os.write
    orig_os_close = os.close
    orig_b64encode = base64.b64encode
    orig_b64decode = base64.b64decode
    orig_list = list
    orig_int = int
    orig_float = float
    orig_str = str
    orig_bytes = bytes
    orig_bool = bool

    class _PipeChannel:
        """Minimal raw-fd JSONL channel using closed-over stdlib bindings."""

        def __init__(self, in_fd: int, out_fd: int) -> None:
            self._in_fd = orig_int(in_fd)
            self._out_fd = orig_int(out_fd)
            self._buf = bytearray()

        def recv(self) -> dict[str, Any] | None:
            while True:
                nl = self._buf.find(b"\n")
                if nl != -1:
                    raw = orig_bytes(self._buf[:nl])
                    del self._buf[: nl + 1]
                    if not raw.strip():
                        raise RuntimeError("empty protocol line from parent")
                    return orig_json_loads(raw.decode("utf-8"))
                chunk = orig_os_read(self._in_fd, 65536)
                if not chunk:
                    return None
                self._buf.extend(chunk)

        def send(self, message: dict[str, Any]) -> None:
            data = (
                orig_json_dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = orig_os_write(self._out_fd, view[written:])
                if n <= 0:
                    raise OSError("short write to protocol pipe")
                written += n

        def close(self) -> None:
            for fd in (self._in_fd, self._out_fd):
                if fd >= 0:
                    try:
                        orig_os_close(fd)
                    except OSError:
                        pass
            self._in_fd = -1
            self._out_fd = -1

    def install_msgpack_shim() -> None:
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
                return {"__bytes_b64__": orig_b64encode(orig_bytes(obj)).decode("ascii")}
            if isinstance(obj, (list, tuple)):
                return [_encode(item) for item in obj]
            if isinstance(obj, dict):
                return {orig_str(k): _encode(v) for k, v in obj.items()}
            return obj

        def _decode(obj: Any) -> Any:
            if isinstance(obj, dict):
                if len(obj) == 1 and "__bytes_b64__" in obj:
                    return orig_b64decode(obj["__bytes_b64__"].encode("ascii"))
                return {k: _decode(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_decode(item) for item in obj]
            return obj

        def packb(obj: Any, use_bin_type: bool = True, **kwargs: Any) -> bytes:
            del use_bin_type, kwargs
            return orig_json_dumps(_encode(obj), separators=(",", ":")).encode("utf-8")

        def unpackb(data: bytes, raw: bool = False, **kwargs: Any) -> Any:
            del raw, kwargs
            return _decode(orig_json_loads(data.decode("utf-8")))

        mod.packb = packb  # type: ignore[attr-defined]
        mod.unpackb = unpackb  # type: ignore[attr-defined]
        sys.modules["msgpack"] = mod

    def install_megatron_redirect(snapshot_dir: Path) -> None:
        """Force megatron.core.inference* imports strictly from snapshot_dir/megatron."""
        root = (snapshot_dir / "megatron").resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"missing megatron snapshot at {root}")

        for name in orig_list(sys.modules):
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
                    spec.submodule_search_locations = [orig_str(pkg_dir)]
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
                            submodule_search_locations=[orig_str(root / rel)],
                        )
                return None

        sys.meta_path.insert(0, _SnapshotFinder())

    def make_engine_metadata(spec: dict[str, Any], *, is_prefill: bool) -> list[dict[str, Any]]:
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
            "request_capacity": orig_int(spec["req_cap"]),
            "ssm_slot_capacity": orig_int(spec["ssm_cap"]),
        }
        if is_prefill:
            entry["ssm_handoff_max_slots"] = orig_int(spec["max_slots"])
        return [entry]

    class _CoordinatorAdapter:
        """Faithful minimal adapter matching upstream DisaggCoordinatorRuntime expectations."""

        def __init__(
            self,
            headers_mod: Any,
            routing_alpha: float,
            on_event: Any,
            np_mod: Any,
            msgpack_mod: Any,
        ) -> None:
            self._headers = headers_mod.Headers
            self._np = np_mod
            self._msgpack = msgpack_mod
            self.prefix_caching_routing_alpha = orig_float(routing_alpha)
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
            return depth / orig_float(len(block_hashes))

        def _send_to_engine(
            self,
            identity: bytes,
            frames: list[bytes],
            *,
            remove_unreachable: bool = True,
        ) -> bool:
            del remove_unreachable
            meta = self._msgpack.unpackb(frames[0], raw=False)
            hdr = orig_int(meta[0])
            req_id = orig_int(meta[1])
            self._on_event(hdr, identity, req_id)
            return True

        def _send_to_client(self, frames: list[bytes]) -> bool:
            meta = self._msgpack.unpackb(frames[1], raw=False)
            hdr = orig_int(meta[0])
            req_id = orig_int(meta[1]) if len(meta) > 1 else -1
            self._on_event(hdr, b"", req_id)
            return True

        def _forget_client_request(self, request_id: int) -> None:
            self.request_id_to_client_id.pop(request_id, None)
            self.request_id_to_client_request_id.pop(request_id, None)

        def _remove_engine(self, identity: bytes) -> None:
            if self.runtime is not None:
                self.runtime.remove_engine(identity)

    def handle_probe(
        msg: dict[str, Any],
        routing_mod: Any,
        sched_mod: Any,
        np_mod: Any,
    ) -> dict[str, Any]:
        """Execute a parent-parameterized contract probe and return raw observations."""
        op = msg["op"]
        select_engine = routing_mod.select_engine
        Scheduler = sched_mod.DisaggCoordinatorScheduler

        if op == "probe_select_engine":
            ids = [orig_str(x).encode("utf-8") for x in msg["identities"]]
            loads = np_mod.array(msg["loads"], dtype=np_mod.int64)
            kwargs: dict[str, Any] = {}
            aff = None
            avail = None
            if msg.get("affinity_scores") is not None:
                aff = np_mod.array(msg["affinity_scores"], dtype=np_mod.float64)
                kwargs["affinity_scores"] = aff
            if msg.get("available_fractions") is not None:
                avail = np_mod.array(msg["available_fractions"], dtype=np_mod.float64)
                kwargs["available_fractions"] = avail
            if msg.get("routing_alpha") is not None:
                kwargs["routing_alpha"] = orig_float(msg["routing_alpha"])
            try:
                picked = select_engine(ids, loads, **kwargs)
                picked_out = (
                    picked.decode("utf-8", errors="replace")
                    if isinstance(picked, bytes)
                    else orig_str(picked)
                )
                return {
                    "op": "probe_result",
                    "exc": None,
                    "picked": picked_out,
                    "loads_after": [orig_int(x) for x in loads.tolist()],
                    "aff_after": (
                        [orig_float(x) for x in aff.tolist()] if aff is not None else None
                    ),
                    "avail_after": (
                        [orig_float(x) for x in avail.tolist()] if avail is not None else None
                    ),
                }
            except Exception as exc:
                return {
                    "op": "probe_result",
                    "exc": type(exc).__name__,
                    "detail": orig_str(exc),
                }

        if op == "probe_scheduler_register_remove":
            eid = orig_str(msg["engine"]).encode("utf-8")
            meta = make_engine_metadata(msg["spec"], is_prefill=True)
            try:
                s = Scheduler()
                cap = s.register_engine(eid, "prefill", meta)
                dup_exc = None
                try:
                    s.register_engine(eid, "prefill", meta)
                except Exception as exc:
                    dup_exc = type(exc).__name__
                s.remove_engine(eid)
                cap_after = s.capacity(eid)
                return {
                    "op": "probe_result",
                    "exc": None,
                    "cap": orig_int(cap) if cap is not None else None,
                    "dup_exc": dup_exc,
                    "cap_after_remove": orig_int(cap_after) if cap_after is not None else None,
                }
            except Exception as exc:
                return {"op": "probe_result", "exc": type(exc).__name__, "detail": orig_str(exc)}

        if op == "probe_scheduler_can_ever_fit":
            eid = orig_str(msg["engine"]).encode("utf-8")
            meta = make_engine_metadata(msg["spec"], is_prefill=True)
            try:
                s = Scheduler()
                s.register_engine(eid, "prefill", meta)
                fits = [orig_bool(s.can_ever_fit(eid, orig_int(q))) for q in msg["queries"]]
                return {"op": "probe_result", "exc": None, "fits": fits}
            except Exception as exc:
                return {"op": "probe_result", "exc": type(exc).__name__, "detail": orig_str(exc)}

        if op == "probe_scheduler_negative_slot_cost":
            peid = orig_str(msg["p_engine"]).encode("utf-8")
            deid = orig_str(msg["d_engine"]).encode("utf-8")
            bad = orig_int(msg["bad_cost"])
            try:
                s = Scheduler()
                s.register_engine(
                    peid, "prefill", make_engine_metadata(msg["p_spec"], is_prefill=True)
                )
                s.register_engine(
                    deid, "decode", make_engine_metadata(msg["d_spec"], is_prefill=False)
                )
                p_exc = None
                try:
                    s.try_reserve_prefill(peid, orig_int(msg["p_req_id"]), bad)
                except Exception as exc:
                    p_exc = type(exc).__name__
                d_exc = None
                try:
                    s.try_reserve(deid, orig_int(msg["d_req_id"]), bad)
                except Exception as exc:
                    d_exc = type(exc).__name__
                return {
                    "op": "probe_result",
                    "exc": None,
                    "prefill_exc": p_exc,
                    "decode_exc": d_exc,
                }
            except Exception as exc:
                return {"op": "probe_result", "exc": type(exc).__name__, "detail": orig_str(exc)}

        if op == "probe_scheduler_release_accounting":
            eid = orig_str(msg["engine"]).encode("utf-8")
            meta = make_engine_metadata(msg["spec"], is_prefill=True)
            try:
                s = Scheduler()
                s.register_engine(eid, "prefill", meta)
                res_out = [
                    orig_bool(s.try_reserve_prefill(eid, orig_int(rid), orig_int(cost)))
                    for rid, cost in msg["reserves"]
                ]
                rel_out = []
                for rid in msg["releases"]:
                    r = s.release_prefill(orig_int(rid))
                    if r is None:
                        rel_out.append(None)
                    elif isinstance(r, bytes):
                        rel_out.append(r.decode("utf-8", errors="replace"))
                    else:
                        rel_out.append(orig_str(r))
                final_load = [orig_int(x) for x in s.prefill_load(eid)]
                return {
                    "op": "probe_result",
                    "exc": None,
                    "reserve_results": res_out,
                    "release_results": rel_out,
                    "final_load": final_load,
                }
            except Exception as exc:
                return {"op": "probe_result", "exc": type(exc).__name__, "detail": orig_str(exc)}

        if op == "probe_scheduler_duplicate_reservation":
            eid = orig_str(msg["engine"]).encode("utf-8")
            meta = make_engine_metadata(msg["spec"], is_prefill=True)
            rid = orig_int(msg["req_id"])
            cost = orig_int(msg["slot_cost"])
            try:
                s = Scheduler()
                s.register_engine(eid, "prefill", meta)
                first = orig_bool(s.try_reserve_prefill(eid, rid, cost))
                second_exc = None
                try:
                    s.try_reserve_prefill(eid, rid, cost)
                except Exception as exc:
                    second_exc = type(exc).__name__
                return {
                    "op": "probe_result",
                    "exc": None,
                    "first": first,
                    "second_exc": second_exc,
                }
            except Exception as exc:
                return {"op": "probe_result", "exc": type(exc).__name__, "detail": orig_str(exc)}

        raise RuntimeError(f"unknown probe op: {op!r}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--proto-in-fd", type=int, required=True)
    parser.add_argument("--proto-out-fd", type=int, required=True)
    args = parser.parse_args()

    ch = _PipeChannel(args.proto_in_fd, args.proto_out_fd)
    try:
        snapshot_dir = Path(sys.path[-1]).resolve()
        install_msgpack_shim()
        install_megatron_redirect(snapshot_dir)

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
            if isinstance(op, str) and op.startswith("probe_"):
                ch.send(handle_probe(msg, routing_mod, sched_mod, np))
            elif op == "start_trace":
                pending_kv_ready.clear()
                tick_events.clear()
                req_decode_cost.clear()
                coord = _CoordinatorAdapter(
                    headers_mod,
                    orig_float(msg["routing_alpha"]),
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
                        make_engine_metadata(spec, is_prefill=True),
                    )
                for spec in msg["decode"]:
                    runtime.register_engine(
                        spec["id"].encode("utf-8"),
                        "decode",
                        "nccl",
                        make_engine_metadata(spec, is_prefill=False),
                    )
                ch.send({"op": "trace_started"})
            elif op == "step":
                assert coord is not None and runtime is not None
                tick_events.clear()
                t0 = orig_perf_counter()

                for rid in msg["decode_done"]:
                    runtime.handle_decode_done(orig_int(rid))
                    flush_kv_ready()

                for rid in msg["prefill_done"]:
                    rid_int = orig_int(rid)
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
                    rid_int = orig_int(arr["request_id"])
                    coord.request_id_to_client_id[rid_int] = b"client"
                    coord.request_id_to_client_request_id[rid_int] = rid_int
                    req_decode_cost[rid_int] = orig_int(arr["decode_slot_cost"])
                    sp = {
                        "prefill_slot_cost": orig_int(arr["prefill_slot_cost"]),
                        "decode_slot_cost": orig_int(arr["decode_slot_cost"]),
                        "prompt_len": orig_int(arr["prompt_len"]),
                        "ttft_slo": orig_int(arr["ttft_slo"]),
                    }
                    runtime.route_submit(
                        rid_int,
                        b"\x00",
                        sp,
                        [orig_int(h) for h in arr["block_hashes"]],
                        b"\x00",
                    )
                    flush_kv_ready()

                decision_ms = (orig_perf_counter() - t0) * 1000.0
                ch.send({
                    "op": "step_result",
                    "tick": orig_int(msg["tick"]),
                    "events": orig_list(tick_events),
                    "decision_ms": orig_float(decision_ms),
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
