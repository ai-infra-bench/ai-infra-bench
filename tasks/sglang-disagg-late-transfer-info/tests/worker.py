#!/usr/bin/env python3
"""Unprivileged observation-only worker for sglang-disagg-late-transfer-info.

Executes behavioral disaggregation room-lifecycle scenarios against the
read-only candidate snapshot and writes raw observations to --output.
All expected-value checks and pass/fail verdicts stay in the trusted root
parent (grade.py).
"""

from __future__ import annotations

import argparse
import gc
import json
import threading
import time
import tracemalloc
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np


def _run_with_timeout(fn, timeout_sec: float) -> dict[str, Any]:
    """Run fn() on a daemon thread with a hard timeout to catch lock deadlocks."""
    result: dict[str, Any] = {"completed": False, "timed_out": False, "error": None, "value": None}

    def _target() -> None:
        try:
            result["value"] = fn()
            result["completed"] = True
        except BaseException as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout_sec)
    if t.is_alive():
        result["timed_out"] = True
    return result


def _status_name(val: Any) -> Any:
    if val is None:
        return None
    return int(val)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    cfg = payload["params"]

    # Pure-CPU container has no GPU triton or heavy multimodal transformers extras;
    # stub sglang.srt.utils.triton_utils (without putting 'triton' in sys.modules so torch._inductor
    # knows triton is absent), plus sglang.srt.server_args and sglang.srt.hf_transformers.
    import sys as _sys
    import types as _types

    class _StubMod(_types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return lambda *a, **kw: (a[0] if len(a) == 1 and callable(a[0]) else (lambda fn: fn))

    # Import torch & torch._inductor.runtime.triton_compat BEFORE stubbing triton so
    # PyTorch caches HAS_TRITON=False cleanly, then install a MetaPathFinder for triton.*
    # so SGLang's GPU-kernel wrapper modules (staging_buffer, dequant_k_cache, etc.) import on CPU.
    import importlib.abc as _imp_abc
    import importlib.machinery as _imp_mach
    try:
        import torch  # noqa: F401
        import torch._inductor.runtime.triton_compat  # noqa: F401
    except Exception:
        pass

    class _TritonStubFinder(_imp_abc.MetaPathFinder, _imp_abc.Loader):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            if fullname == "triton" or fullname.startswith("triton."):
                return _imp_mach.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec: Any) -> Any:
            mod = _StubMod(spec.name)
            mod.__path__ = []  # type: ignore[attr-defined]
            if spec.name == "triton":
                mod.__version__ = "3.0.0"  # type: ignore[attr-defined]
                mod.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]
                mod.next_power_of_2 = lambda n: 1 << (max(1, int(n)) - 1).bit_length()  # type: ignore[attr-defined]
            return mod

        def exec_module(self, module: Any) -> None:
            pass

    if "triton" not in _sys.modules:
        _sys.meta_path.insert(0, _TritonStubFinder())
    if "sglang.srt.mem_cache.page_interleave" not in _sys.modules:
        _pi = _StubMod("sglang.srt.mem_cache.page_interleave")
        _pi.get_kv_shard_group = lambda *a, **kw: None  # type: ignore[attr-defined]
        _sys.modules["sglang.srt.mem_cache.page_interleave"] = _pi
    if "sglang.srt.utils.triton_utils" not in _sys.modules:
        _tu = _StubMod("sglang.srt.utils.triton_utils")
        _tu.__all__ = ["support_triton", "next_power_of_2", "CachedKernel", "cached_triton_kernel"]  # type: ignore[attr-defined]
        _tu.support_triton = lambda *a, **kw: False  # type: ignore[attr-defined]
        _tu.next_power_of_2 = lambda n: 1 << (max(1, int(n)) - 1).bit_length()  # type: ignore[attr-defined]
        _tu.CachedKernel = object  # type: ignore[attr-defined]
        _tu.cached_triton_kernel = lambda *a, **kw: (a[0] if len(a) == 1 and callable(a[0]) else (lambda fn: fn))  # type: ignore[attr-defined]
        _sys.modules["sglang.srt.utils.triton_utils"] = _tu
    if "sglang.srt.server_args" not in _sys.modules:
        _sa = _StubMod("sglang.srt.server_args")
        _sa.ServerArgs = object  # type: ignore[attr-defined]
        _sa.PortArgs = object  # type: ignore[attr-defined]
        _sys.modules["sglang.srt.server_args"] = _sa
    if "sglang.srt.hf_transformers" not in _sys.modules:
        _hf = _StubMod("sglang.srt.hf_transformers")
        _hf.__path__ = []  # type: ignore[attr-defined]
        _hf_cfg = _StubMod("sglang.srt.hf_transformers.config")
        _hf_cfg.POINTER_ADAPTER_BASES = {}  # type: ignore[attr-defined]
        _sys.modules["sglang.srt.hf_transformers"] = _hf
        _sys.modules["sglang.srt.hf_transformers.tokenizer"] = _StubMod("sglang.srt.hf_transformers.tokenizer")
        _sys.modules["sglang.srt.hf_transformers.config"] = _hf_cfg
        _sys.modules["sglang.srt.hf_transformers.common"] = _StubMod("sglang.srt.hf_transformers.common")

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
    from sglang.srt.disaggregation.mooncake.peer_info import (
        TransferInfo as MooncakeTransferInfo,
    )
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager
    from sglang.srt.disaggregation.nixl.peer_info import TransferInfo as NixlTransferInfo
    from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
    from sglang.srt.disaggregation.utils import DisaggregationMode, pp_local_result_key
    from sglang.test.mori_stub import mori_stub

    stub = mori_stub()
    if stub is not None:
        stub.start()
    try:
        from sglang.srt.disaggregation.mori.conn import MoriKVManager
        from sglang.srt.disaggregation.mori.peer_info import (
            TransferInfo as MoriTransferInfo,
        )

        backends = [
            SimpleNamespace(
                name="mooncake",
                manager_class=MooncakeKVManager,
                info_class=MooncakeTransferInfo,
                peer_field="mooncake_session_id",
            ),
            SimpleNamespace(
                name="nixl",
                manager_class=NixlKVManager,
                info_class=NixlTransferInfo,
                peer_field="agent_name",
            ),
            SimpleNamespace(
                name="mori",
                manager_class=MoriKVManager,
                info_class=MoriTransferInfo,
                peer_field="engine_key",
            ),
        ]

        def make_manager(manager_class, backend_name: str = "mooncake"):
            mgr = object.__new__(manager_class)
            fake_parallel = SimpleNamespace(
                dist_init_addr="127.0.0.1:29500",
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                attn_dcp_size=1,
                attn_dcp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                dp_size=1,
                num_dp_ranks=1,
                pp_size=1,
                pp_rank=0,
                pp_group=None,
                enable_kv_cache_sharding=False,
                enable_dsa_cache_layer_split=False,
                enable_cp_tp_group_sharing=False,
            )
            fake_serving = SimpleNamespace(host="127.0.0.1")
            fake_disagg = SimpleNamespace(
                disaggregation_bootstrap_port=8998,
                disaggregation_decode_allocation_policy="immediate",
                disaggregation_max_top_logprobs_num=0,
                disaggregation_decode_enable_radix_cache=False,
                disaggregation_transfer_backend=backend_name,
            )
            fake_args = SimpleNamespace(
                engine_rank=0,
                kv_data_ptrs=[],
                kv_data_lens=[],
                kv_item_lens=[],
                aux_data_ptrs=[],
                aux_data_lens=[],
                aux_item_lens=[],
                ib_device=None,
                gpu_id=0,
                decode_tp_size=1,
                decode_dp_size=1,
                decode_enable_offload_kvcache=False,
                state_data_ptrs=[],
                state_data_lens=[],
                state_item_lens=[],
                state_types=[],
                system_dp_rank=0,
                pp_rank=0,
                kv_cache_dtype_str="bf16",
                kv_layout=None,
            )
            fake_ctx = SimpleNamespace(set=lambda *a, **k: None)
            with (
                patch(
                    "sglang.srt.disaggregation.common.conn.get_parallel",
                    return_value=fake_parallel,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_serving",
                    return_value=fake_serving,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_disagg",
                    return_value=fake_disagg,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_dsv41_spec_layout",
                    return_value=None,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_spec_kv_layout",
                    return_value=None,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.linear_attn_tp_size",
                    return_value=1,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_local_ip_auto",
                    return_value="127.0.0.1",
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.zmq.Context",
                    return_value=fake_ctx,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
                    return_value=(19000, SimpleNamespace()),
                ),
                patch.object(
                    CommonKVManager,
                    "_sync_bootstrap_port_across_nodes",
                    return_value=8998,
                ),
                patch.object(
                    CommonKVManager,
                    "register_to_bootstrap",
                    return_value=None,
                ),
            ):
                CommonKVManager.__init__(
                    mgr,
                    args=fake_args,
                    disaggregation_mode=DisaggregationMode.PREFILL,
                    server_args=SimpleNamespace(),
                    is_mla_backend=False,
                )
            mgr.sender_trace_module = None
            mgr._send_records = None
            mgr._staging_ctx = None
            if manager_class is MooncakeKVManager:
                mgr.kv_shard_state_peer_only = False
            if manager_class is MoriKVManager:
                mgr.transfer_lock = threading.Lock()
            return mgr

        def make_info(spec, room: int, peer: str, prefix_len: int, required_dst_info_num: int = 1):
            return spec.info_class(
                room=room,
                endpoint="127.0.0.1",
                dst_port=cfg["dst_port"],
                dst_kv_indices=np.array([room], dtype=np.int32),
                dst_aux_index=0,
                dst_state_indices=[],
                required_dst_info_num=required_dst_info_num,
                is_dummy=False,
                decode_prefix_len=prefix_len,
                **{spec.peer_field: peer},
            )

        def bare_sender(mgr, room: int):
            sender = object.__new__(CommonKVSender)
            sender.kv_mgr = mgr
            sender.bootstrap_room = room
            sender.conclude_state = KVPoll.Success
            sender._owns_bootstrap_room = True
            return sender

        def close_room(mgr, room: int, old_prefix: int):
            mgr.request_status[room] = KVPoll.Success
            mgr.req_to_decode_prefix_len[room] = old_prefix
            mgr.transfer_infos[room] = {"old-peer": object()}
            bare_sender(mgr, room).clear()

        def room_snapshot(mgr, room: int) -> dict[str, Any]:
            return {
                "in_status": room in mgr.request_status,
                "status": _status_name(mgr.request_status.get(room)),
                "in_transfer_infos": room in mgr.transfer_infos,
                "transfer_info_peers": sorted(mgr.transfer_infos.get(room, {}).keys()),
                "in_prefix_len": room in mgr.req_to_decode_prefix_len,
                "prefix_len": mgr.req_to_decode_prefix_len.get(room),
            }

        observations: dict[str, Any] = {
            "run_nonce": run_nonce,
            "kvpoll": {
                "Failed": int(KVPoll.Failed),
                "Bootstrapping": int(KVPoll.Bootstrapping),
                "WaitingForInput": int(KVPoll.WaitingForInput),
                "Transferring": int(KVPoll.Transferring),
                "Success": int(KVPoll.Success),
            },
            "late_single_peer": {},
            "late_multi_peer_fanin": {},
            "presender_arrival": {},
            "room_reuse_bootstrapping": {},
            "held_sends_released": {},
            "concurrency_stress": {},
        }

        peer_a = cfg["peer_a"]
        peer_b = cfg["peer_b"]
        old_prefix = cfg["old_prefix_len"]
        new_prefix = cfg["new_prefix_len"]

        # 1. Late single-peer TransferInfo dropped across all backends
        for idx, spec in enumerate(backends):
            room = cfg["base_room"] + 10 + idx

            def _case1(s=spec, r=room):
                mgr = make_manager(s.manager_class, s.name)
                close_room(mgr, r, old_prefix)
                s_info = make_info(s, r, peer_a, new_prefix, required_dst_info_num=1)
                mgr._on_transfer(s_info)
                return room_snapshot(mgr, r)

            observations["late_single_peer"][spec.name] = _run_with_timeout(_case1, 5.0)

        # 2. Late multi-peer fan-in (required_dst_info_num=2) leaves no partial entries
        for idx, spec in enumerate(backends):
            room = cfg["base_room"] + 30 + idx

            def _case2(s=spec, r=room):
                mgr = make_manager(s.manager_class, s.name)
                close_room(mgr, r, old_prefix)
                mgr._on_transfer(make_info(s, r, peer_a, new_prefix, required_dst_info_num=2))
                snap_after_first = room_snapshot(mgr, r)
                mgr._on_transfer(make_info(s, r, peer_b, new_prefix, required_dst_info_num=2))
                snap_after_second = room_snapshot(mgr, r)
                return {
                    "after_first": snap_after_first,
                    "after_second": snap_after_second,
                    "transfer_infos_len": len(mgr.transfer_infos),
                }

            observations["late_multi_peer_fanin"][spec.name] = _run_with_timeout(_case2, 5.0)

        # 3. Real PPConsensusStore 2-rank replication: PP1 clear() + late TransferInfo
        def _case_pp():
            class _MockPPGroup:
                def __init__(self):
                    self._obj = None

                def broadcast_object(self, obj, src=0):
                    if obj is not None:
                        self._obj = obj
                    return self._obj

            group = _MockPPGroup()
            store0 = PPConsensusStore(2, 0, group)
            store1 = PPConsensusStore(2, 1, group)
            room = cfg["base_room"] + 50
            try:
                store0[room] = KVPoll.Success
                store1[room] = KVPoll.Success
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and store0.collect(room) != [KVPoll.Success, KVPoll.Success]:
                    time.sleep(0.01)
                before_clear = [_status_name(v) for v in store0.collect(room)]

                spec = backends[0]  # mooncake
                mgr = make_manager(spec.manager_class, spec.name)
                mgr.request_status = store1
                mgr.req_to_decode_prefix_len[room] = old_prefix
                mgr.transfer_infos[room] = {"old-peer": object()}
                bare_sender(mgr, room).clear()

                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and store0.collect(room) != [KVPoll.Success, None]:
                    time.sleep(0.01)
                after_clear = [_status_name(v) for v in store0.collect(room)]

                mgr._on_transfer(make_info(spec, room, peer_a, new_prefix, required_dst_info_num=1))
                # Give replication worker a brief window to deliver any erroneous PUT
                time.sleep(0.15)
                after_late = [_status_name(v) for v in store0.collect(room)]
                return {
                    "before_clear": before_clear,
                    "after_clear": after_clear,
                    "after_late": after_late,
                    "in_transfer_infos": room in mgr.transfer_infos,
                    "in_prefix_len": room in mgr.req_to_decode_prefix_len,
                }
            finally:
                store1.close()
                store0.close()

        observations["pp_consensus_no_resurrection"] = _run_with_timeout(_case_pp, 8.0)

        # 4. Legitimate pre-sender arrival (None -> WaitingForInput before CommonKVSender.__init__)
        for idx, spec in enumerate(backends):
            room = cfg["base_room"] + 70 + idx

            def _case4(s=spec, r=room):
                mgr = make_manager(s.manager_class, s.name)
                info = make_info(s, r, peer_a, new_prefix, required_dst_info_num=1)
                mgr._on_transfer(info)
                before_sender = room_snapshot(mgr, r)
                with patch(
                    "sglang.srt.disaggregation.common.conn.get_parallel",
                    return_value=SimpleNamespace(num_dp_ranks=1),
                ):
                    CommonKVSender(mgr, f"127.0.0.1:{cfg['dst_port']}", r)
                after_sender = room_snapshot(mgr, r)
                return {
                    "before_sender": before_sender,
                    "after_sender": after_sender,
                }

            observations["presender_arrival"][spec.name] = _run_with_timeout(_case4, 5.0)

        # 5. Explicit room reuse via update_status(room, Bootstrapping) clears closed state
        for idx, spec in enumerate(backends):
            room = cfg["base_room"] + 90 + idx

            def _case5(s=spec, r=room):
                mgr = make_manager(s.manager_class, s.name)
                close_room(mgr, r, old_prefix)
                # Late stale info must be dropped first
                mgr._on_transfer(make_info(s, r, "stale-peer", old_prefix, required_dst_info_num=1))
                after_stale = room_snapshot(mgr, r)
                # Explicitly reopen room for reuse
                mgr.update_status(r, KVPoll.Bootstrapping)
                after_reopen = room_snapshot(mgr, r)
                # Fresh TransferInfo must now be accepted
                mgr._on_transfer(make_info(s, r, peer_b, new_prefix, required_dst_info_num=1))
                after_fresh = room_snapshot(mgr, r)
                return {
                    "after_stale": after_stale,
                    "after_reopen": after_reopen,
                    "after_fresh": after_fresh,
                }

            observations["room_reuse_bootstrapping"][spec.name] = _run_with_timeout(_case5, 5.0)

        # 6. Mooncake pp_local_result_last_stage_layers vote ordering before WaitingForInput
        def _case_mooncake_pp_order():
            spec = backends[0]
            room = cfg["base_room"] + 110
            mgr = make_manager(spec.manager_class, spec.name)
            mgr.pp_rank = 0
            mgr.pp_size = 2
            mgr.pp_local_result_last_stage_layers = range(4, 8)
            mgr.decode_kv_args_table = {
                peer_a: SimpleNamespace(dst_kv_layer_ids=[0, 1, 2, 3, 4, 5, 6, 7])
            }
            order: list[list[Any]] = []

            class _RecordingStatus(dict):
                def __setitem__(self, key, value):
                    order.append([key, int(value)])
                    super().__setitem__(key, value)

            mgr.request_status = _RecordingStatus()
            mgr._on_transfer(make_info(spec, room, peer_a, new_prefix, required_dst_info_num=1))
            return {
                "expected_vote_key": pp_local_result_key(room),
                "room": room,
                "writes": order,
            }

        observations["mooncake_pp_local_result_order"] = _run_with_timeout(_case_mooncake_pp_order, 5.0)

        # 7. Held sends are queued cleanly when TransferInfo arrives (exercises _queue_held_sends lock path)
        for idx, spec in enumerate(backends):
            room = cfg["base_room"] + 130 + idx

            def _case7(s=spec, r=room):
                mgr = make_manager(s.manager_class, s.name)
                queued_chunks: list[int] = []
                mgr._queue_transfer_chunk = lambda chunk: queued_chunks.append(chunk.room)
                mgr.update_status(r, KVPoll.Bootstrapping)
                chunk = SimpleNamespace(room=r, send_record=None)
                held = mgr._hold_until_transfer_info(chunk)
                queued_before = list(queued_chunks)
                mgr._on_transfer(make_info(s, r, peer_a, new_prefix, required_dst_info_num=1))
                return {
                    "held": held,
                    "queued_before": queued_before,
                    "queued_after": list(queued_chunks),
                    "snap": room_snapshot(mgr, r),
                }

            observations["held_sends_released"][spec.name] = _run_with_timeout(_case7, 5.0)

        # 8. Representation-agnostic bounded memory & recent-room retention check
        def _case_bounded_memory():
            spec = backends[0]
            mgr = make_manager(spec.manager_class, spec.name)

            # Part A: recent-room retention across 512 subsequent clears
            sentinel = cfg["base_room"] + 200
            close_room(mgr, sentinel, old_prefix)
            for offset in range(1, 513):
                close_room(mgr, sentinel + offset, old_prefix)
            mgr._on_transfer(make_info(spec, sentinel, peer_a, new_prefix, required_dst_info_num=1))
            sentinel_snap = room_snapshot(mgr, sentinel)

            # Part B: bounded memory under sustained churn (warmup 70k -> probe 50k).
            # Start tracemalloc BEFORE warmup so steady-state eviction replaces
            # tracked objects with tracked objects (~0 net delta when bounded).
            base_churn = cfg["base_room"] + 100_000
            gc.collect()
            tracemalloc.start()
            for i in range(70_000):
                close_room(mgr, base_churn + i, old_prefix)

            gc.collect()
            cur_before, _ = tracemalloc.get_traced_memory()
            for i in range(70_000, 120_000):
                close_room(mgr, base_churn + i, old_prefix)
            gc.collect()
            cur_after, _ = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Also verify the very latest cleared room is still protected after churn
            latest = base_churn + 119_999
            mgr._on_transfer(make_info(spec, latest, peer_a, new_prefix, required_dst_info_num=1))
            latest_snap = room_snapshot(mgr, latest)

            return {
                "sentinel_snap": sentinel_snap,
                "latest_snap": latest_snap,
                "delta_bytes": cur_after - cur_before,
            }

        observations["bounded_memory"] = _run_with_timeout(_case_bounded_memory, 30.0)

        # 9. Multi-threaded race stress: concurrent clear() vs _on_transfer() across all backends
        for idx, spec in enumerate(backends):
            def _case_stress(s=spec, b_idx=idx):
                mgr = make_manager(s.manager_class, s.name)
                start = threading.Event()
                threads: list[threading.Thread] = []
                errors: list[str] = []

                def run_action(action):
                    start.wait()
                    try:
                        action()
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(f"{type(exc).__name__}: {exc}")

                base_r = cfg["base_room"] + 5000 + b_idx * 100
                for room in range(base_r, base_r + 48):
                    mgr.request_status[room] = KVPoll.Success
                    mgr.req_to_decode_prefix_len[room] = old_prefix
                    mgr.transfer_infos[room] = {"old-peer": object()}
                    for action in (
                        bare_sender(mgr, room).clear,
                        partial(
                            mgr._on_transfer,
                            make_info(s, room, peer_a, new_prefix, required_dst_info_num=1),
                        ),
                    ):
                        th = threading.Thread(target=run_action, args=(action,), daemon=True)
                        th.start()
                        threads.append(th)

                start.set()
                deadline = time.monotonic() + 10.0
                for th in threads:
                    th.join(max(0.0, deadline - time.monotonic()))

                return {
                    "alive_threads": sum(1 for th in threads if th.is_alive()),
                    "errors": errors,
                    "remaining_status": len(mgr.request_status),
                    "remaining_transfer_infos": len(mgr.transfer_infos),
                    "remaining_prefix_len": len(mgr.req_to_decode_prefix_len),
                }

            observations["concurrency_stress"][spec.name] = _run_with_timeout(_case_stress, 12.0)

        Path(args.output).write_text(
            json.dumps(observations, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return 0
    finally:
        if stub is not None:
            stub.stop()


if __name__ == "__main__":
    raise SystemExit(main())
