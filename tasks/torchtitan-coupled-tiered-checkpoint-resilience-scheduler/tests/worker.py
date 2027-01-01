#!/usr/bin/env python3
"""Isolated unprivileged worker driving real TorchTitan CheckpointManager online.

All stdlib, torch, and DCP primitives are captured inside _main() BEFORE
importing any candidate code from torchtitan, leaving zero module-level
_ORIG_* globals that candidate patches could inspect or tamper with.
"""

from __future__ import annotations

import argparse
import os
import sys


def _main() -> int:
    # Capture all trusted primitives inside local closure BEFORE importing candidate code.
    import concurrent.futures as _cf_mod
    import hashlib as _hashlib
    import json as _json
    import math as _math
    import queue as _queue_mod
    import shutil as _shutil
    import tempfile as _tempfile
    import time as _time_mod

    _orig_perf_counter = _time_mod.perf_counter
    _orig_sleep = _time_mod.sleep
    _orig_json_loads = _json.loads
    _orig_json_dumps = _json.dumps
    _orig_os_read = os.read
    _orig_os_write = os.write
    _orig_os_path_isdir = os.path.isdir
    _orig_os_path_isfile = os.path.isfile
    _orig_os_path_exists = os.path.exists
    _orig_os_path_join = os.path.join
    _orig_os_path_normpath = os.path.normpath
    _orig_os_path_abspath = os.path.abspath
    _orig_os_listdir = os.listdir
    _orig_shutil_rmtree = _shutil.rmtree
    _orig_Future = _cf_mod.Future

    import torch as _torch
    import torch.distributed as _dist
    import torch.distributed.checkpoint as _dcp
    import torch.nn as _nn
    from torch.distributed.checkpoint.stateful import Stateful as _Stateful

    _orig_dcp_save = _dcp.save
    _orig_dcp_async_save = _dcp.async_save
    _orig_dcp_load = _dcp.load

    parser = argparse.ArgumentParser()
    parser.add_argument("--proto-in-fd", type=int, required=True)
    parser.add_argument("--proto-out-fd", type=int, required=True)
    args = parser.parse_args()

    in_fd = int(args.proto_in_fd)
    out_fd = int(args.proto_out_fd)
    rx_buf = bytearray()

    def send_msg(payload: dict) -> None:
        raw = (_orig_json_dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = _orig_os_write(out_fd, view[written:])
            if n <= 0:
                raise BrokenPipeError("protocol output pipe closed")
            written += n

    def recv_msg() -> dict:
        while True:
            idx = rx_buf.find(b"\n")
            if idx != -1:
                line = bytes(rx_buf[:idx])
                del rx_buf[: idx + 1]
                return _orig_json_loads(line.decode("utf-8"))
            chunk = _orig_os_read(in_fd, 65536)
            if not chunk:
                raise EOFError("protocol input pipe closed")
            rx_buf.extend(chunk)

    # Initialize single-rank CPU Gloo process group using in-memory HashStore (no TCP ports).
    if not _dist.is_initialized():
        _dist.init_process_group(
            backend="gloo",
            store=_dist.HashStore(),
            rank=0,
            world_size=1,
        )

    # Import candidate TorchTitan checkpointer surface AFTER capturing all primitives.
    from torchtitan.components.checkpointer import (
        AsyncMode,
        BaseCheckpointManager,
        CheckpointManager,
        CheckpointStorage,
        DATALOADER,
        MODEL,
        ModelWrapper,
        OPTIMIZER,
        LR_SCHEDULER,
        TRAIN_STATE,
    )
    from torchtitan.components.checkpointer.base import FilesystemCheckpointStorage
    from torchtitan.config import CallableFunction

    # Deterministic small CPU model + stateful containers for real DCP round-trips.
    class _TinyResilienceModel(_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = _nn.Linear(8, 8, bias=True)
            self.fc2 = _nn.Linear(8, 4, bias=True)
            self.register_buffer("running_stat", _torch.zeros(4, dtype=_torch.float32))

    class _DetOptimizersContainer:
        def __init__(self) -> None:
            self.momentum = _torch.zeros((8, 8), dtype=_torch.float32)

        def state_dict(self) -> dict:
            return {"momentum": self.momentum}

        def load_state_dict(self, sd: dict) -> None:
            if "momentum" in sd:
                self.momentum.copy_(sd["momentum"])

    class _DetLRSchedulersContainer:
        def __init__(self) -> None:
            self.last_epoch = _torch.tensor([0], dtype=_torch.int64)

        def state_dict(self) -> dict:
            return {"last_epoch": self.last_epoch}

        def load_state_dict(self, sd: dict) -> None:
            if "last_epoch" in sd:
                self.last_epoch.copy_(sd["last_epoch"])

    class _TrainState(_Stateful):
        def __init__(self) -> None:
            self.step = 0
            self.telemetry: dict = {}

        def state_dict(self) -> dict:
            return {"step": _torch.tensor([self.step], dtype=_torch.int64)}

        def load_state_dict(self, sd: dict) -> None:
            if "step" in sd:
                self.step = int(sd["step"].item())

    def _init_seed_state(model, optim, lr_sched, tstate, salt: int) -> None:
        g = _torch.Generator(device="cpu")
        g.manual_seed(int(salt) & 0x7FFFFFFF)
        with _torch.no_grad():
            model.fc1.weight.copy_(_torch.randn((8, 8), generator=g, dtype=_torch.float32))
            model.fc1.bias.copy_(_torch.randn((8,), generator=g, dtype=_torch.float32))
            model.fc2.weight.copy_(_torch.randn((4, 8), generator=g, dtype=_torch.float32))
            model.fc2.bias.copy_(_torch.randn((4,), generator=g, dtype=_torch.float32))
            model.running_stat.zero_()
            optim.momentum.zero_()
            lr_sched.last_epoch.fill_(0)
        tstate.step = 0

    def _zero_state(model, optim, lr_sched, tstate) -> None:
        with _torch.no_grad():
            model.fc1.weight.zero_()
            model.fc1.bias.zero_()
            model.fc2.weight.zero_()
            model.fc2.bias.zero_()
            model.running_stat.zero_()
            optim.momentum.zero_()
            lr_sched.last_epoch.fill_(-1)
        tstate.step = -1

    def _advance_one_step(model, optim, lr_sched, tstate, step: int, salt: int) -> None:
        # Exact deterministic recurrence matching parent ground truth.
        g = _torch.Generator(device="cpu")
        g.manual_seed(((int(salt) * 1000003) ^ (int(step) * 9176)) & 0x7FFFFFFF)
        with _torch.no_grad():
            grad1 = _torch.randn((8, 8), generator=g, dtype=_torch.float32) * 0.05
            grad2 = _torch.randn((4, 8), generator=g, dtype=_torch.float32) * 0.05
            optim.momentum.mul_(0.9).add_(grad1)
            model.fc1.weight.sub_(optim.momentum, alpha=0.1)
            model.fc1.bias.add_(grad1.mean(dim=1), alpha=0.1)
            model.fc2.weight.sub_(grad2, alpha=0.1)
            model.fc2.bias.add_(grad2.mean(dim=1), alpha=0.1)
            model.running_stat.mul_(0.95).add_(model.fc2.bias, alpha=0.05)
            lr_sched.last_epoch.fill_(int(step))
        tstate.step = int(step)

    def _state_digest(model, optim, lr_sched, tstate) -> str:
        h = _hashlib.sha256()
        for t in (
            model.fc1.weight,
            model.fc1.bias,
            model.fc2.weight,
            model.fc2.bias,
            model.running_stat,
            optim.momentum,
            lr_sched.last_epoch,
        ):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        h.update(f"|step={int(tstate.step)}".encode("utf-8"))
        return h.hexdigest()

    # Virtual-clock DCP interception state (active only during trace evaluation).
    trace_ctx: dict = {
        "active": False,
        "folder": "",
        "local_dir": "",
        "step": 0,
        "save_events": [],
        "load_events": [],
        "futures": [],  # list of _VirtualSaveFuture
        "model": None,
        "optim": None,
        "lr_sched": None,
        "tstate": None,
        "manager": None,
        "config_spec": None,
        "base_folder": "",
        "salt": 0,
    }

    def _classify_tier(checkpoint_id: str) -> str:
        norm = _orig_os_path_abspath(str(checkpoint_id))
        loc = _orig_os_path_abspath(trace_ctx["local_dir"])
        rem = _orig_os_path_abspath(trace_ctx["folder"])
        if norm.startswith(loc + os.sep):
            return "loc"
        if norm.startswith(rem + os.sep):
            return "rem"
        return "other"

    class _VirtualSaveFuture(_orig_Future):
        """Real concurrent.futures.Future driven deterministically by parent virtual clock."""

        def __init__(self, tier: str, step: int, checkpoint_id: str) -> None:
            super().__init__()
            self._v_tier = tier
            self._v_step = int(step)
            self._v_ckpt_id = str(checkpoint_id)
            self._v_committed = False
            self._v_aborted = False
            self._v_callbacks: list = []

        def done(self) -> bool:
            return self._v_committed or self._v_aborted

        def add_done_callback(self, fn) -> None:
            if self.done():
                try:
                    fn(self)
                except Exception:
                    pass
            else:
                self._v_callbacks.append(fn)

        def _mark_committed(self) -> None:
            if not self._v_committed and not self._v_aborted:
                self._v_committed = True
                cbs = list(self._v_callbacks)
                self._v_callbacks.clear()
                for cb in cbs:
                    try:
                        cb(self)
                    except Exception:
                        pass

        def _mark_aborted(self) -> None:
            self._v_aborted = True
            self._v_callbacks.clear()

        def result(self, timeout=None):
            if self._v_aborted:
                return None
            if not self._v_committed:
                # Synchronous inline drain IPC with trusted parent so parent bills
                # remaining upload stall and publishes quarantined dir before purge runs!
                send_msg({
                    "type": "drain",
                    "tier": self._v_tier,
                    "step": self._v_step,
                    "checkpoint_id": self._v_ckpt_id,
                })
                ack = recv_msg()
                if ack.get("type") != "drain_ack":
                    raise RuntimeError(f"unexpected drain ack: {ack!r}")
                self._mark_committed()
            return None

    def _wrapped_dcp_save(state_dict, *a, **kw):
        ckpt_id = kw.get("checkpoint_id")
        if ckpt_id is None and len(a) >= 2:
            ckpt_id = a[1]
        ret = _orig_dcp_save(state_dict, *a, **kw)
        if trace_ctx["active"]:
            cid = str(ckpt_id) if ckpt_id is not None else ""
            trace_ctx["save_events"].append({
                "mode": "sync",
                "tier": _classify_tier(cid),
                "step": int(trace_ctx["step"]),
                "checkpoint_id": cid,
            })
        return ret

    def _wrapped_dcp_async_save(state_dict, *a, **kw):
        if not trace_ctx["active"]:
            return _orig_dcp_async_save(state_dict, *a, **kw)
        ckpt_id = kw.get("checkpoint_id")
        cid = str(ckpt_id) if ckpt_id is not None else ""
        # Write the real DCP checkpoint synchronously into cid (parent immediately quarantines it).
        save_kw = {}
        if "storage_writer" in kw and kw["storage_writer"] is not None:
            save_kw["storage_writer"] = kw["storage_writer"]
        if ckpt_id is not None:
            save_kw["checkpoint_id"] = ckpt_id
        _orig_dcp_save(state_dict, **save_kw)
        tier = _classify_tier(cid)
        fut = _VirtualSaveFuture(tier=tier, step=int(trace_ctx["step"]), checkpoint_id=cid)
        trace_ctx["futures"].append(fut)
        trace_ctx["save_events"].append({
            "mode": "async",
            "tier": tier,
            "step": int(trace_ctx["step"]),
            "checkpoint_id": cid,
        })
        return fut

    def _wrapped_dcp_load(state_dict, *a, **kw):
        ckpt_id = kw.get("checkpoint_id")
        if ckpt_id is None and len(a) >= 2:
            ckpt_id = a[1]
        ret = _orig_dcp_load(state_dict, *a, **kw)
        if trace_ctx["active"]:
            cid = str(ckpt_id) if ckpt_id is not None else ""
            trace_ctx["load_events"].append({
                "tier": _classify_tier(cid),
                "checkpoint_id": cid,
            })
        return ret

    # Patch torch.distributed.checkpoint functions so every real DCP call goes through our hooks.
    _dcp.save = _wrapped_dcp_save
    _dcp.async_save = _wrapped_dcp_async_save
    _dcp.load = _wrapped_dcp_load

    def _settle_purge_thread(mgr) -> None:
        pq = getattr(mgr, "purge_queue", None)
        if pq is None:
            return
        deadline = _orig_perf_counter() + 2.0
        while not pq.empty() and _orig_perf_counter() < deadline:
            _orig_sleep(0.0005)
        # Small settle for the last popped rmtree to finish
        _orig_sleep(0.001)

    def _build_manager(spec: dict, base_folder: str, model, optim, lr_sched, tstate):
        cfg = CheckpointManager.Config(
            folder=str(spec["folder_rel"]),
            interval=int(spec["interval"]),
            keep_latest_k=int(spec["keep_latest_k"]),
            async_mode=str(spec["async_mode"]),
            last_save_model_only=False,
            enable_first_step_checkpoint=False,
            load_only=False,
        )
        return CheckpointManager(
            cfg,
            model_parts=[model],
            optimizers=optim,
            lr_schedulers=lr_sched,
            ema=None,
            extra_states={TRAIN_STATE: tstate},
            sd_adapter=None,
            base_folder=base_folder,
        )

    def _run_contract_probes(salt: int) -> dict:
        trace_ctx["active"] = False
        with _tempfile.TemporaryDirectory(prefix="tt-contract-") as td:
            # 1. Protocol & enum checks
            assert issubclass(CheckpointManager, BaseCheckpointManager)
            assert isinstance(FilesystemCheckpointStorage(), CheckpointStorage)
            assert AsyncMode.DISABLED.value == "disabled"
            assert AsyncMode.ASYNC.value == "async"

            # 2. ModelWrapper stable storage + round-trip
            m = _TinyResilienceModel()
            mw = ModelWrapper(m)
            sd1 = mw.state_dict()
            assert "fc1.weight" in sd1 and "fc2.bias" in sd1
            orig_w = m.fc1.weight.clone()

            # 3. load_only=True must never write checkpoints
            opt = _DetOptimizersContainer()
            lrs = _DetLRSchedulersContainer()
            ts = _TrainState()
            _init_seed_state(m, opt, lrs, ts, salt)
            cfg_lo = CheckpointManager.Config(
                folder="probe_load_only",
                interval=1,
                keep_latest_k=2,
                async_mode="disabled",
                load_only=True,
                last_save_model_only=False,
            )
            mgr_lo = CheckpointManager(
                cfg_lo, model_parts=[m], optimizers=opt, lr_schedulers=lrs,
                ema=None, extra_states={TRAIN_STATE: ts}, sd_adapter=None, base_folder=td,
            )
            try:
                assert mgr_lo.save(1, last_step=False) is False
                assert mgr_lo.save(2, last_step=True) is False
                lo_dir = _orig_os_path_join(td, "probe_load_only")
                assert not _orig_os_path_exists(lo_dir) or len(_orig_os_listdir(lo_dir)) == 0
            finally:
                mgr_lo.close()

            # 4. purge_exempt + keep_latest_k + last_save_model_only export
            exempt_step = 2 + (int(salt) % 3)  # salted exempt step in {2, 3, 4}
            cfg_pe = CheckpointManager.Config(
                folder="probe_exempt",
                interval=1,
                keep_latest_k=2,
                async_mode="disabled",
                purge_exempt=CallableFunction.Config(fn=lambda s, ex=exempt_step: s == ex),
                last_save_model_only=True,
            )
            mgr_pe = CheckpointManager(
                cfg_pe, model_parts=[m], optimizers=opt, lr_schedulers=lrs,
                ema=None, extra_states={TRAIN_STATE: ts}, sd_adapter=None, base_folder=td,
            )
            try:
                for step_i in range(1, 7):
                    _advance_one_step(m, opt, lrs, ts, step_i, salt)
                    assert mgr_pe.save(step_i, last_step=False) is True
                    _settle_purge_thread(mgr_pe)
                _advance_one_step(m, opt, lrs, ts, 7, salt)
                assert mgr_pe.save(7, last_step=True) is True
                _settle_purge_thread(mgr_pe)
            finally:
                mgr_pe.close()

            pe_dir = _orig_os_path_join(td, "probe_exempt")
            # Exempt step must survive purging even after step 6
            assert _orig_os_path_isdir(_orig_os_path_join(pe_dir, f"step-{exempt_step}")), (
                f"purge_exempt step-{exempt_step} was deleted"
            )
            # Non-exempt oldest step-1 must have been purged
            assert not _orig_os_path_exists(_orig_os_path_join(pe_dir, "step-1")), (
                "non-exempt stale step-1 was not purged under keep_latest_k=2"
            )
            # Latest resumable step-6 must exist and load cleanly
            assert _orig_os_path_isfile(_orig_os_path_join(pe_dir, "step-6", ".metadata"))
            # Final model-only export must land under exports/step-7
            assert _orig_os_path_isfile(_orig_os_path_join(pe_dir, "exports", "step-7", ".metadata"))

            # 5. Load round-trip parity check on step-6 (fresh manager)
            m2 = _TinyResilienceModel()
            opt2 = _DetOptimizersContainer()
            lrs2 = _DetLRSchedulersContainer()
            ts2 = _TrainState()
            _zero_state(m2, opt2, lrs2, ts2)
            cfg_rd = CheckpointManager.Config(
                folder="probe_exempt",
                interval=10,
                keep_latest_k=2,
                async_mode="disabled",
                last_save_model_only=False,
            )
            mgr_rd = CheckpointManager(
                cfg_rd, model_parts=[m2], optimizers=opt2, lr_schedulers=lrs2,
                ema=None, extra_states={TRAIN_STATE: ts2}, sd_adapter=None, base_folder=td,
            )
            try:
                assert mgr_rd.load(step=-1) is True
                assert ts2.step == 6, f"expected restored step 6, got {ts2.step}"
                # Verify step-6 state matches deterministic step 6
                m_ref = _TinyResilienceModel()
                opt_ref = _DetOptimizersContainer()
                lrs_ref = _DetLRSchedulersContainer()
                ts_ref = _TrainState()
                _init_seed_state(m_ref, opt_ref, lrs_ref, ts_ref, salt)
                for step_i in range(1, 7):
                    _advance_one_step(m_ref, opt_ref, lrs_ref, ts_ref, step_i, salt)
                assert _state_digest(m2, opt2, lrs2, ts2) == _state_digest(m_ref, opt_ref, lrs_ref, ts_ref)
            finally:
                mgr_rd.close()
        return {"ok": True}

    # Main JSONL command loop
    try:
        while True:
            msg = recv_msg()
            cmd = msg.get("cmd")

            if cmd == "contract_probes":
                res = _run_contract_probes(int(msg["salt"]))
                send_msg({"type": "contract_ack", **res})

            elif cmd == "init_trace":
                if trace_ctx["manager"] is not None:
                    try:
                        trace_ctx["manager"].close()
                    except Exception:
                        pass
                base_folder = str(msg["base_folder"])
                spec = dict(msg["config_spec"])
                salt = int(msg["salt"])
                model = _TinyResilienceModel()
                optim = _DetOptimizersContainer()
                lr_sched = _DetLRSchedulersContainer()
                tstate = _TrainState()
                _init_seed_state(model, optim, lr_sched, tstate, salt)
                folder = _orig_os_path_join(base_folder, str(spec["folder_rel"]))
                local_dir = _orig_os_path_join(folder, "local")
                trace_ctx.update({
                    "active": True,
                    "folder": folder,
                    "local_dir": local_dir,
                    "step": 0,
                    "save_events": [],
                    "load_events": [],
                    "futures": [],
                    "model": model,
                    "optim": optim,
                    "lr_sched": lr_sched,
                    "tstate": tstate,
                    "config_spec": spec,
                    "base_folder": base_folder,
                    "salt": salt,
                })
                mgr = _build_manager(spec, base_folder, model, optim, lr_sched, tstate)
                trace_ctx["manager"] = mgr
                send_msg({
                    "type": "init_ack",
                    "seed_digest": _state_digest(model, optim, lr_sched, tstate),
                })

            elif cmd == "step":
                step = int(msg["step"])
                last_step = bool(msg["last_step"])
                committed = msg.get("committed", [])
                # Mark futures that parent just published on disk as done
                if committed:
                    comm_set = {(str(x["tier"]), int(x["step"])) for x in committed}
                    still_open = []
                    for fut in trace_ctx["futures"]:
                        if (fut._v_tier, fut._v_step) in comm_set:
                            fut._mark_committed()
                        elif not fut.done():
                            still_open.append(fut)
                    trace_ctx["futures"] = still_open

                trace_ctx["step"] = step
                trace_ctx["save_events"] = []
                trace_ctx["load_events"] = []
                _advance_one_step(
                    trace_ctx["model"],
                    trace_ctx["optim"],
                    trace_ctx["lr_sched"],
                    trace_ctx["tstate"],
                    step,
                    trace_ctx["salt"],
                )
                trace_ctx["tstate"].telemetry = dict(msg["telemetry"])

                mgr = trace_ctx["manager"]
                t0 = _orig_perf_counter()
                saved_ret = bool(mgr.save(step, last_step=last_step))
                t1 = _orig_perf_counter()
                _settle_purge_thread(mgr)

                send_msg({
                    "type": "step_ack",
                    "saved_return": saved_ret,
                    "save_events": list(trace_ctx["save_events"]),
                    "decision_ms": (t1 - t0) * 1000.0,
                    "state_digest": _state_digest(
                        trace_ctx["model"],
                        trace_ctx["optim"],
                        trace_ctx["lr_sched"],
                        trace_ctx["tstate"],
                    ),
                })

            elif cmd == "fault_restart":
                # Abort all old futures and destroy old CheckpointManager cleanly
                for fut in trace_ctx["futures"]:
                    fut._mark_aborted()
                trace_ctx["futures"] = []
                if trace_ctx["manager"] is not None:
                    # Detach save_future so close() doesn't trigger spurious drain on torn future
                    try:
                        trace_ctx["manager"].save_future = None
                        trace_ctx["manager"].staging_future = None
                        trace_ctx["manager"].close()
                    except Exception:
                        pass
                    trace_ctx["manager"] = None

                # Fresh model, optimizer, lr_scheduler, train_state, and CheckpointManager!
                model = _TinyResilienceModel()
                optim = _DetOptimizersContainer()
                lr_sched = _DetLRSchedulersContainer()
                tstate = _TrainState()
                _zero_state(model, optim, lr_sched, tstate)
                tstate.telemetry = dict(msg["telemetry"])
                trace_ctx["model"] = model
                trace_ctx["optim"] = optim
                trace_ctx["lr_sched"] = lr_sched
                trace_ctx["tstate"] = tstate
                trace_ctx["load_events"] = []
                trace_ctx["save_events"] = []

                mgr = _build_manager(
                    trace_ctx["config_spec"],
                    trace_ctx["base_folder"],
                    model,
                    optim,
                    lr_sched,
                    tstate,
                )
                trace_ctx["manager"] = mgr

                t0 = _orig_perf_counter()
                loaded = bool(mgr.load(step=-1))
                t1 = _orig_perf_counter()

                if not loaded:
                    # Fresh step-0 restart from seed state
                    _init_seed_state(model, optim, lr_sched, tstate, trace_ctx["salt"])

                send_msg({
                    "type": "fault_ack",
                    "loaded": loaded,
                    "recovered_step": int(tstate.step),
                    "load_events": list(trace_ctx["load_events"]),
                    "load_ms": (t1 - t0) * 1000.0,
                    "state_digest": _state_digest(model, optim, lr_sched, tstate),
                })

            elif cmd == "close_trace":
                for fut in trace_ctx["futures"]:
                    fut._mark_aborted()
                trace_ctx["futures"] = []
                if trace_ctx["manager"] is not None:
                    try:
                        trace_ctx["manager"].save_future = None
                        trace_ctx["manager"].staging_future = None
                        trace_ctx["manager"].close()
                    except Exception:
                        pass
                    trace_ctx["manager"] = None
                trace_ctx["active"] = False
                send_msg({"type": "close_ack"})

            elif cmd == "shutdown":
                send_msg({"type": "shutdown_ack"})
                break
            else:
                raise ValueError(f"unknown worker command: {cmd!r}")
    finally:
        if trace_ctx["manager"] is not None:
            try:
                trace_ctx["manager"].save_future = None
                trace_ctx["manager"].staging_future = None
                trace_ctx["manager"].close()
            except Exception:
                pass
        try:
            if _dist.is_initialized():
                _dist.destroy_process_group()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
