"""Unprivileged observation-only worker for Mooncake TE batch completion race task.

Runs under setpriv UID 65534 with `python3 -I` and a read-only snapshot of the
candidate LMCache tree appended AFTER stdlib and site-packages. Exercises only
public APIs and writes raw JSON observations to the inherited O_CLOEXEC pipe FD.
All grading/verdict computation happens in the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    P2PL2Adapter,
    P2PL2AdapterConfig,
)
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.transfer_channel.impl.mooncake_te_impl import (
    INVALID_BATCH_ID,
    MooncakeTeTransferChannelClient,
)
from lmcache.v1.memory_allocators.tensor_memory_allocator import TensorMemoryAllocator
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.transport.futures import MessagingFuture


def _write_obs_fd(output_fd: int, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    view = memoryview(encoded)
    written = 0
    try:
        while written < len(encoded):
            n = os.write(output_fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, "short write to observation pipe")
            written += n
    finally:
        os.close(output_fd)


def _key(tag: str, idx: int) -> ObjectKey:
    return ObjectKey(chunk_hash=f"{tag}-{idx}".encode(), model_name="m", kv_rank=0)


@dataclass
class _SubmittedBatch:
    operation: str
    target_hostname: str
    local_ptrs: list[int]
    remote_ptrs: list[int]
    lengths: list[int]
    task_statuses: list[int]
    freed: bool = False


class _FakeLegacyEngine:
    """Models Mooncake TE bindings without batch_transfer_check_status.

    transfer_check_status inspects only task index 0 and frees the batch handle
    immediately upon returning any non-zero status. Re-polling a freed handle
    records an error and raises AssertionError.
    """

    def __init__(
        self,
        *,
        start_batch_id: int = 100,
        support_free_batch_id: bool = False,
        free_raises: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._next_batch_id = start_batch_id
        self.batches: dict[int, _SubmittedBatch] = {}
        self.submit_order: list[int] = []
        self.check_calls: list[int] = []
        self.freed_batches: list[int] = []
        self.explicit_freed: list[int] = []
        self.repoll_errors: list[str] = []
        self.fail_on_submit_index: int | None = None
        self.fail_return_value: int = 0
        self.fail_raises: bool = False
        self._submit_count = 0
        self._free_raises = free_raises
        self._flaky_batch_id: int | None = None
        self._flaky_raised = False
        if support_free_batch_id:
            self.free_batch_id = self._free_batch_id

    def _submit(
        self,
        operation: str,
        target_hostname: str,
        local_ptrs: list[int],
        remote_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        with self._lock:
            idx = self._submit_count
            self._submit_count += 1
            if self.fail_on_submit_index is not None and idx == self.fail_on_submit_index:
                if self.fail_raises:
                    raise RuntimeError("injected submit failure")
                return self.fail_return_value

            batch_id = self._next_batch_id
            self._next_batch_id += 1
            self.batches[batch_id] = _SubmittedBatch(
                operation=operation,
                target_hostname=target_hostname,
                local_ptrs=list(local_ptrs),
                remote_ptrs=list(remote_ptrs),
                lengths=list(lengths),
                task_statuses=[0] * len(local_ptrs),
            )
            self.submit_order.append(batch_id)
            return batch_id

    def batch_transfer_async_read(
        self,
        target_hostname: str,
        local_ptrs: list[int],
        remote_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        return self._submit("READ", target_hostname, local_ptrs, remote_ptrs, lengths)

    def batch_transfer_async_write(
        self,
        target_hostname: str,
        local_ptrs: list[int],
        remote_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        return self._submit("WRITE", target_hostname, local_ptrs, remote_ptrs, lengths)

    def transfer_check_status(self, batch_id: int) -> int:
        with self._lock:
            if self._flaky_batch_id == batch_id and not self._flaky_raised:
                self._flaky_raised = True
                raise RuntimeError("transient poll failure")
            self.check_calls.append(batch_id)
            batch = self.batches[batch_id]
            if batch.freed:
                msg = f"repoll:{batch_id}"
                self.repoll_errors.append(msg)
                raise AssertionError(f"batch_id {batch_id} polled after being freed")
            status = batch.task_statuses[0]
            if status != 0:
                batch.freed = True
                self.freed_batches.append(batch_id)
            return status

    def _free_batch_id(self, batch_id: int) -> int:
        with self._lock:
            if self._free_raises:
                raise RuntimeError("free_batch_id failed")
            batch = self.batches[batch_id]
            if batch.freed:
                msg = f"double_free:{batch_id}"
                self.repoll_errors.append(msg)
                raise AssertionError(f"batch_id {batch_id} double-freed")
            batch.freed = True
            self.freed_batches.append(batch_id)
            self.explicit_freed.append(batch_id)
            return 0

    def set_object_status(self, object_index: int, status: int) -> None:
        with self._lock:
            seen = 0
            for batch_id in self.submit_order:
                batch = self.batches[batch_id]
                count = len(batch.task_statuses)
                if object_index < seen + count:
                    batch.task_statuses[object_index - seen] = status
                    return
                seen += count
            raise IndexError(f"object_index {object_index} out of range")

    def arm_transient_poll_error(self, batch_id: int) -> None:
        with self._lock:
            self._flaky_batch_id = batch_id
            self._flaky_raised = False


class _FakeModernEngine(_FakeLegacyEngine):
    """Models Mooncake TE bindings exposing whole-batch status polling.

    Supports both transfer_check_status(batch_id) and
    batch_transfer_check_status(batch_ids) with identical whole-batch semantics.
    """

    def __init__(self, *, start_batch_id: int = 500) -> None:
        super().__init__(start_batch_id=start_batch_id, support_free_batch_id=True)
        self.batch_check_calls: list[list[int]] = []

    def _evaluate_whole_batch(self, batch_id: int) -> int:
        batch = self.batches[batch_id]
        if batch.freed:
            msg = f"repoll:{batch_id}"
            self.repoll_errors.append(msg)
            raise AssertionError(f"batch_id {batch_id} polled after being freed")
        statuses = batch.task_statuses
        for status in statuses:
            if status not in (0, 1, -1, -2):
                batch.freed = True
                self.freed_batches.append(batch_id)
                return status
        if any(status == -2 for status in statuses):
            batch.freed = True
            self.freed_batches.append(batch_id)
            return -2
        if any(status == -1 for status in statuses):
            batch.freed = True
            self.freed_batches.append(batch_id)
            return -2 if any(status == 0 for status in statuses) else -1
        if any(status == 0 for status in statuses):
            return 0
        batch.freed = True
        self.freed_batches.append(batch_id)
        return 1

    def transfer_check_status(self, batch_id: int) -> int:
        with self._lock:
            self.check_calls.append(batch_id)
            return self._evaluate_whole_batch(batch_id)

    def batch_transfer_check_status(self, batch_ids: list[int]) -> list[int]:
        with self._lock:
            self.batch_check_calls.append(list(batch_ids))
            return [self._evaluate_whole_batch(bid) for bid in batch_ids]


class _StubContext:
    def __init__(self, engine: Any, local_base: int, size: int = 65536) -> None:
        self._l1_memory_desc = L1MemoryDesc(ptr=local_base, size=size, align_bytes=256)
        self._engine = engine

    @property
    def l1_memory_desc(self) -> L1MemoryDesc:
        return self._l1_memory_desc

    @property
    def mooncake_te_engine(self) -> Any:
        return self._engine


def _make_client(
    engine: Any, local_base: int, remote_base: int
) -> MooncakeTeTransferChannelClient:
    return MooncakeTeTransferChannelClient(
        context=_StubContext(engine, local_base),  # type: ignore[arg-type]
        remote_session_id="127.0.0.1:18591",
        remote_buffer_ptr=remote_base,
    )


def _sample_addrs(
    count: int, align: int = 256
) -> tuple[list[TransferChannelAddress], list[TransferChannelAddress]]:
    local = [TransferChannelAddress(offset=i * align, size=align) for i in range(count)]
    remote = [
        TransferChannelAddress(offset=(i + 1) * (align * 2), size=align)
        for i in range(count)
    ]
    return local, remote


def _result_dict(res: TransferChannelTransferResult) -> dict[str, Any]:
    undrained = getattr(res, "undrained_mask", None)
    return {
        "finished": bool(res.is_finished()),
        "succeeded_mask": [bool(x) for x in res.succeeded_mask],
        "undrained_mask": [bool(x) for x in undrained] if isinstance(undrained, (list, tuple)) else None,
    }


def _norm_undrained(res: TransferChannelTransferResult, count: int) -> list[bool] | None:
    undrained = getattr(res, "undrained_mask", None)
    if not isinstance(undrained, (list, tuple)):
        return None
    if len(undrained) == 0:
        return [False] * count
    return [bool(x) for x in undrained]


def _raises(exc_type: type[BaseException], fn) -> bool:
    try:
        fn()
    except exc_type:
        return True
    except BaseException:
        return False
    return False


def _observe_api_contract(mask_sample: list[bool]) -> dict[str, Any]:
    a = TransferChannelTransferResult(finished=False)
    b = TransferChannelTransferResult(finished=False)
    has_attr = hasattr(a, "undrained_mask")
    if not has_attr:
        return {"has_undrained_mask": False}
    default_empty = list(a.undrained_mask) == []
    a.undrained_mask.append(True)
    independent = list(b.undrained_mask) == []
    c = TransferChannelTransferResult(
        finished=True,
        succeeded_mask=[not x for x in mask_sample],
        undrained_mask=list(mask_sample),
    )
    return {
        "has_undrained_mask": True,
        "default_empty": default_empty,
        "independent": independent,
        "roundtrip_ok": (
            c.is_finished() is True
            and list(c.succeeded_mask) == [not x for x in mask_sample]
            and list(c.undrained_mask) == list(mask_sample)
        ),
    }


def _observe_modern(
    local_base: int, remote_base: int, count: int, start_bid: int, unexpected_code: int
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for op in ("READ", "WRITE"):
        engine = _FakeModernEngine(start_batch_id=start_bid)
        client = _make_client(engine, local_base, remote_base)
        local, remote = _sample_addrs(count)
        tid = (
            client.submit_read(local, remote)
            if op == "READ"
            else client.submit_write(local, remote)
        )
        single_batch = len(engine.submit_order) == 1
        bid = engine.submit_order[0] if single_batch else -1
        batch_len_ok = (
            single_batch
            and engine.batches[bid].operation == op
            and engine.batches[bid].local_ptrs == [local_base + a.offset for a in local]
            and engine.batches[bid].remote_ptrs == [remote_base + a.offset for a in remote]
            and engine.batches[bid].lengths == [a.size for a in local]
        )
        engine.set_object_status(0, 1)
        mid = client.query_status(tid)
        freed_mid = list(engine.freed_batches)
        for i in range(1, count):
            engine.set_object_status(i, 1)
        done = client.query_status(tid)
        second_key_err = _raises(KeyError, lambda: client.query_status(tid))
        out[op] = {
            "single_batch": single_batch,
            "batch_len_ok": batch_len_ok,
            "mid_finished": bool(mid.is_finished()),
            "freed_mid": freed_mid,
            "done_finished": bool(done.is_finished()),
            "succeeded_mask": [bool(x) for x in done.succeeded_mask],
            "undrained_norm": _norm_undrained(done, count),
            "freed_once": engine.freed_batches == [bid],
            "repoll_errors": list(engine.repoll_errors),
            "second_key_err": second_key_err,
        }

    # Drained failure (-1)
    eng_fail = _FakeModernEngine(start_batch_id=start_bid + 10)
    cli_fail = _make_client(eng_fail, local_base, remote_base)
    local, remote = _sample_addrs(count)
    tid = cli_fail.submit_read(local, remote)
    eng_fail.set_object_status(0, 1)
    eng_fail.set_object_status(1, -1)
    for i in range(2, count):
        eng_fail.set_object_status(i, 1)
    r_fail = cli_fail.query_status(tid)
    out["drained_minus_one"] = {
        "finished": bool(r_fail.is_finished()),
        "succeeded_mask": [bool(x) for x in r_fail.succeeded_mask],
        "undrained_norm": _norm_undrained(r_fail, count),
        "repoll_errors": list(eng_fail.repoll_errors),
        "second_key_err": _raises(KeyError, lambda: cli_fail.query_status(tid)),
    }

    # Explicit timeout (-2)
    eng_to = _FakeModernEngine(start_batch_id=start_bid + 20)
    cli_to = _make_client(eng_to, local_base, remote_base)
    tid = cli_to.submit_read(local, remote)
    eng_to.set_object_status(0, 1)
    eng_to.set_object_status(1, -2)
    for i in range(2, count):
        eng_to.set_object_status(i, 1)
    r_to = cli_to.query_status(tid)
    out["timeout_minus_two"] = {
        "finished": bool(r_to.is_finished()),
        "succeeded_mask": [bool(x) for x in r_to.succeeded_mask],
        "undrained_norm": _norm_undrained(r_to, count),
        "repoll_errors": list(eng_to.repoll_errors),
    }

    # One failed (-1) + sibling in flight (0) -> Mooncake returns -2
    eng_race = _FakeModernEngine(start_batch_id=start_bid + 30)
    cli_race = _make_client(eng_race, local_base, remote_base)
    tid = cli_race.submit_read(local[:2], remote[:2])
    race_bid = eng_race.submit_order[0]
    eng_race.set_object_status(0, -1)
    r_race = cli_race.query_status(tid)
    out["one_failed_one_inflight"] = {
        "finished": bool(r_race.is_finished()),
        "succeeded_mask": [bool(x) for x in r_race.succeeded_mask],
        "undrained_norm": _norm_undrained(r_race, 2),
        "freed_once": eng_race.freed_batches == [race_bid],
        "repoll_errors": list(eng_race.repoll_errors),
        "second_key_err": _raises(KeyError, lambda: cli_race.query_status(tid)),
    }

    # Unexpected status code -> RuntimeError and task dropped
    eng_bad = _FakeModernEngine(start_batch_id=start_bid + 40)
    cli_bad = _make_client(eng_bad, local_base, remote_base)
    tid = cli_bad.submit_read(local[:2], remote[:2])
    eng_bad.set_object_status(0, unexpected_code)
    out["unexpected_status"] = {
        "raised_runtime": _raises(RuntimeError, lambda: cli_bad.query_status(tid)),
        "dropped_after": _raises(KeyError, lambda: cli_bad.query_status(tid)),
    }
    return out


def _observe_legacy(
    local_base: int, remote_base: int, count: int, start_bid: int
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for op in ("READ", "WRITE"):
        engine = _FakeLegacyEngine(start_batch_id=start_bid)
        client = _make_client(engine, local_base, remote_base)
        local, remote = _sample_addrs(count)
        tid = (
            client.submit_read(local, remote)
            if op == "READ"
            else client.submit_write(local, remote)
        )
        split_ok = len(engine.submit_order) == count
        per_buf_ok = split_ok and all(
            engine.batches[bid].operation == op
            and engine.batches[bid].local_ptrs == [local_base + local[i].offset]
            and engine.batches[bid].remote_ptrs == [remote_base + remote[i].offset]
            and engine.batches[bid].lengths == [local[i].size]
            for i, bid in enumerate(engine.submit_order)
        )
        if not split_ok:
            out[op] = {"split_ok": False, "submit_count": len(engine.submit_order)}
            continue

        batch0 = engine.submit_order[0]
        engine.set_object_status(0, 1)
        mid1 = client.query_status(tid)
        # Subsequent poll must NOT touch batch0 again
        batch0_polls_after_1 = engine.check_calls.count(batch0)
        engine.set_object_status(1, -1)
        mid2 = client.query_status(tid)
        batch0_polls_after_2 = engine.check_calls.count(batch0)
        for i in range(2, count):
            engine.set_object_status(i, 1)
        done = client.query_status(tid)
        batch0_polls_after_3 = engine.check_calls.count(batch0)
        out[op] = {
            "split_ok": split_ok,
            "per_buf_ok": per_buf_ok,
            "mid1_finished": bool(mid1.is_finished()),
            "mid2_finished": bool(mid2.is_finished()),
            "done_finished": bool(done.is_finished()),
            "succeeded_mask": [bool(x) for x in done.succeeded_mask],
            "undrained_norm": _norm_undrained(done, count),
            "batch0_poll_counts": [
                batch0_polls_after_1,
                batch0_polls_after_2,
                batch0_polls_after_3,
            ],
            "repoll_errors": list(engine.repoll_errors),
            "second_key_err": _raises(KeyError, lambda: client.query_status(tid)),
            "unknown_key_err": _raises(KeyError, lambda: client.query_status(tid + 999)),
        }

    # Mixed [-1, -2] isolates undrained flag to index 1 only
    eng_iso = _FakeLegacyEngine(start_batch_id=start_bid + 50)
    cli_iso = _make_client(eng_iso, local_base, remote_base)
    local2, remote2 = _sample_addrs(2)
    tid_iso = cli_iso.submit_read(local2, remote2)
    if len(eng_iso.submit_order) != 2:
        out["undrained_isolation"] = {"split_ok": False}
    else:
        eng_iso.set_object_status(0, -1)
        mid_iso = cli_iso.query_status(tid_iso)
        eng_iso.set_object_status(1, -2)
        done_iso = cli_iso.query_status(tid_iso)
        out["undrained_isolation"] = {
            "split_ok": True,
            "mid_finished": bool(mid_iso.is_finished()),
            "done_finished": bool(done_iso.is_finished()),
            "succeeded_mask": [bool(x) for x in done_iso.succeeded_mask],
            "undrained_norm": _norm_undrained(done_iso, 2),
            "repoll_errors": list(eng_iso.repoll_errors),
            "second_key_err": _raises(KeyError, lambda: cli_iso.query_status(tid_iso)),
        }

    # Single buffer on legacy submits 1 batch
    eng_one = _FakeLegacyEngine(start_batch_id=start_bid + 70)
    cli_one = _make_client(eng_one, local_base, remote_base)
    local1, remote1 = _sample_addrs(1)
    tid_one = cli_one.submit_read(local1, remote1)
    mid_one = cli_one.query_status(tid_one)
    eng_one.set_object_status(0, 1)
    done_one = cli_one.query_status(tid_one)
    out["single_buffer"] = {
        "submit_count": len(eng_one.submit_order),
        "mid_finished": bool(mid_one.is_finished()),
        "done_finished": bool(done_one.is_finished()),
        "succeeded_mask": [bool(x) for x in done_one.succeeded_mask],
        "repoll_errors": list(eng_one.repoll_errors),
    }
    return out


def _observe_partial_submit(
    local_base: int, remote_base: int, start_bid: int
) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    modes = [
        ("zero", 0, False),
        ("invalid", INVALID_BATCH_ID, False),
        ("negative", -7, False),
        ("raises", 0, True),
    ]
    for mode_name, ret_val, should_raise in modes:
        for op in ("READ", "WRITE"):
            engine = _FakeLegacyEngine(
                start_batch_id=start_bid, support_free_batch_id=True
            )
            engine.fail_on_submit_index = 2
            engine.fail_return_value = ret_val
            engine.fail_raises = should_raise
            client = _make_client(engine, local_base, remote_base)
            local, remote = _sample_addrs(4)
            submit_raised = False
            try:
                tid = (
                    client.submit_read(local, remote)
                    if op == "READ"
                    else client.submit_write(local, remote)
                )
            except BaseException:
                submit_raised = True
                cases[f"{mode_name}_{op}"] = {"submit_raised": True}
                continue

            submitted_count = len(engine.submit_order)
            freed_before_poll = list(engine.freed_batches)
            if submitted_count != 2:
                cases[f"{mode_name}_{op}"] = {
                    "submit_raised": False,
                    "submitted_count": submitted_count,
                }
                continue
            b0, b1 = engine.submit_order
            m0 = client.query_status(tid)
            engine.set_object_status(0, 1)
            m1 = client.query_status(tid)
            engine.set_object_status(1, 1)
            done = client.query_status(tid)
            cases[f"{mode_name}_{op}"] = {
                "submit_raised": submit_raised,
                "submitted_count": submitted_count,
                "freed_before_poll": freed_before_poll,
                "m0_finished": bool(m0.is_finished()),
                "m1_finished": bool(m1.is_finished()),
                "done_finished": bool(done.is_finished()),
                "succeeded_mask": [bool(x) for x in done.succeeded_mask],
                "undrained_norm": _norm_undrained(done, 4),
                "freed_match": engine.freed_batches == [b0, b1],
                "repoll_errors": list(engine.repoll_errors),
                "second_key_err": _raises(KeyError, lambda: client.query_status(tid)),
            }

    first_fail: dict[str, Any] = {}
    for mode_name, ret_val, should_raise in modes:
        engine = _FakeLegacyEngine(start_batch_id=start_bid + 90, support_free_batch_id=True)
        engine.fail_on_submit_index = 0
        engine.fail_return_value = ret_val
        engine.fail_raises = should_raise
        client = _make_client(engine, local_base, remote_base)
        local, remote = _sample_addrs(3)
        raised_runtime = _raises(RuntimeError, lambda: client.submit_read(local, remote))
        first_fail[mode_name] = {
            "raised_runtime": raised_runtime,
            "submit_count": len(engine.submit_order),
            "no_task_registered": _raises(KeyError, lambda: client.query_status(0)),
        }

    return {"later_fail": cases, "first_fail": first_fail}


def _observe_poll_exception_retirement(local_base: int, remote_base: int) -> dict[str, Any]:
    engine = _FakeLegacyEngine(start_batch_id=900)
    client = _make_client(engine, local_base, remote_base)
    local, remote = _sample_addrs(2)
    tid = client.submit_read(local, remote)
    if len(engine.submit_order) != 2:
        return {"split_ok": False}
    b0, b1 = engine.submit_order
    engine.set_object_status(0, 1)
    engine.arm_transient_poll_error(b1)
    first_raised = _raises(RuntimeError, lambda: client.query_status(tid))
    polls_b0_before = engine.check_calls.count(b0)
    engine.set_object_status(1, 1)
    done = client.query_status(tid)
    polls_b0_after = engine.check_calls.count(b0)
    return {
        "split_ok": True,
        "first_raised": first_raised,
        "polls_b0_before": polls_b0_before,
        "polls_b0_after": polls_b0_after,
        "done_finished": bool(done.is_finished()),
        "succeeded_mask": [bool(x) for x in done.succeeded_mask],
        "undrained_norm": _norm_undrained(done, 2),
        "repoll_errors": list(engine.repoll_errors),
    }


def _observe_empty_validation_close(local_base: int, remote_base: int) -> dict[str, Any]:
    eng = _FakeModernEngine(start_batch_id=1200)
    cli = _make_client(eng, local_base, remote_base)
    local, remote = _sample_addrs(2)

    empty_tid = cli.submit_read([], [])
    empty_submits = len(eng.submit_order)
    empty_res = cli.query_status(empty_tid)
    empty_second_err = _raises(KeyError, lambda: cli.query_status(empty_tid))

    bad_region = _raises(ValueError, lambda: cli.submit_read(local, remote, local_region=1))
    bad_len = _raises(ValueError, lambda: cli.submit_read(local[:1], remote))
    bad_size = _raises(
        ValueError,
        lambda: cli.submit_read(
            [TransferChannelAddress(offset=0, size=256)],
            [TransferChannelAddress(offset=0, size=512)],
        ),
    )

    # close() WITH free_batch_id
    pending_tid = cli.submit_read(local, remote)
    bid = eng.submit_order[0]
    cli.close()
    close_with_free_ok = eng.explicit_freed == [bid] and _raises(
        KeyError, lambda: cli.query_status(pending_tid)
    )

    # close() WITHOUT free_batch_id
    eng_nofree = _FakeLegacyEngine(start_batch_id=1300, support_free_batch_id=False)
    cli_nofree = _make_client(eng_nofree, local_base, remote_base)
    tid_nf = cli_nofree.submit_read(local, remote)
    cli_nofree.close()
    close_no_free_ok = _raises(KeyError, lambda: cli_nofree.query_status(tid_nf))

    # close() WITH free_batch_id raising RuntimeError (best-effort, must not crash)
    eng_raise = _FakeLegacyEngine(
        start_batch_id=1400, support_free_batch_id=True, free_raises=True
    )
    cli_raise = _make_client(eng_raise, local_base, remote_base)
    tid_rf = cli_raise.submit_read(local, remote)
    cli_raise.close()
    close_free_raises_ok = _raises(KeyError, lambda: cli_raise.query_status(tid_rf))

    return {
        "empty_submits": empty_submits,
        "empty_finished": bool(empty_res.is_finished()),
        "empty_succeeded": [bool(x) for x in empty_res.succeeded_mask],
        "empty_second_err": empty_second_err,
        "bad_region": bad_region,
        "bad_len": bad_len,
        "bad_size": bad_size,
        "close_with_free_ok": close_with_free_ok,
        "close_no_free_ok": close_no_free_ok,
        "close_free_raises_ok": close_free_raises_ok,
    }


def _make_cpu_l1_manager(
    total_bytes: int = 1024, align_bytes: int = 256, *, wrap_not_impl_pin: bool = False
):
    class _UnpinnableObj:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def is_pinned(self) -> bool:
            raise NotImplementedError("pinning not supported")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    class _CpuPoolMemoryManager:
        def __init__(self) -> None:
            self._pool = torch.empty(total_bytes, dtype=torch.uint8)
            self._alloc = TensorMemoryAllocator(self._pool, align_bytes=align_bytes)
            self._desc = L1MemoryDesc(
                ptr=self._pool.data_ptr(), size=total_bytes, align_bytes=align_bytes
            )
            self._wrapped: dict[int, Any] = {}

        def allocate(self, layout_desc: MemoryLayoutDesc, count: int):
            objs = self._alloc.batched_allocate(
                layout_desc.shapes,
                layout_desc.dtypes,
                count,
                fmt=MemoryFormat.KV_2LTD,
            )
            if objs is None:
                return L1Error.OUT_OF_MEMORY, []
            if wrap_not_impl_pin:
                out = []
                for obj in objs:
                    w = _UnpinnableObj(obj)
                    self._wrapped[id(w)] = obj
                    out.append(w)
                return L1Error.SUCCESS, out
            return L1Error.SUCCESS, objs

        def free(self, mem_objs) -> L1Error:
            unwrapped = [self._wrapped.pop(id(o), o) for o in mem_objs]
            if unwrapped:
                self._alloc.batched_free(unwrapped)
            return L1Error.SUCCESS

        def get_memory_usage(self) -> tuple[int, int]:
            free = self._alloc.address_manager.get_free_size()
            total = self._alloc.address_manager.get_heap_size()
            return total - free, total

        def get_l1_memory_desc(self) -> L1MemoryDesc:
            return self._desc

        def close(self) -> None:
            pass

        def memcheck(self) -> bool:
            return self._alloc.memcheck()

    class _CpuL1Manager(BaseL1Manager):
        @property
        def backend_type(self) -> L1BackendType:
            return L1BackendType.DRAM

        def get_memory_tags(self) -> MemoryTags:
            return MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)

    l1_cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=total_bytes,
            use_lazy=False,
            align_bytes=align_bytes,
        ),
    )
    return _CpuL1Manager(l1_cfg, _CpuPoolMemoryManager())


def _answered(value: Any) -> MessagingFuture:
    fut: MessagingFuture = MessagingFuture()
    fut.set_result(value)
    return fut


@contextmanager
def _p2p_adapter(load_timeout_s: float = 10.0):
    req_client = MagicMock(spec=P2PClient)
    tc_ctx = MagicMock()
    tc_client = MagicMock()
    tc_ctx.get_transfer_channel_client.return_value = tc_client
    tc_ctx.get_transfer_channel_address.side_effect = lambda pairs: [
        TransferChannelAddress(offset=o, size=s) for o, s in pairs
    ]
    notifier = MagicMock()
    with (
        patch.object(p2p_mod, "P2PClient", return_value=req_client, create=True),
        patch.object(
            p2p_mod, "get_transfer_channel_context", return_value=tc_ctx, create=True
        ),
        patch.object(p2p_mod, "PeriodicEventNotifier", create=True) as mock_pen,
    ):
        mock_pen.get.return_value = notifier
        config = P2PL2AdapterConfig(
            peer_mq_server_url="grpc://peer:9555",
            peer_transfer_channel_server_url="peer:7600",
            lookup_timeout_s=10.0,
            load_timeout_s=load_timeout_s,
            write_enabled=False,
            store_timeout_s=10.0,
        )
        adapter = P2PL2Adapter(config)
        try:
            yield adapter, req_client, tc_client
        finally:
            adapter.close()


def _register_remote_addrs(
    adapter: P2PL2Adapter,
    req_client: Any,
    keys: list[ObjectKey],
    addrs: list[TransferChannelAddress],
    remote_tid: int,
) -> None:
    req_client.p2p_lookup_and_lock.return_value = _answered(remote_tid)
    req_client.p2p_query_lookup_results.return_value = _answered(addrs)
    lookup_tid = adapter.submit_lookup_and_lock_task(keys, {})
    bitmap = adapter.query_lookup_and_lock_result(lookup_tid)
    assert bitmap is not None and bitmap.popcount() == len(keys)


def _observe_quarantine(local_base: int, remote_base: int) -> dict[str, Any]:
    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    l1_mgr = _make_cpu_l1_manager(1024, 256)
    res_out: dict[str, Any] = {}
    try:
        # Case A: Modern engine returns -2 (one failed, one in flight) -> quarantine 512 bytes
        keys_a = [_key("a", 0), _key("a", 1)]
        res_a = l1_mgr.reserve_write(keys_a, [False, False], layout, tag="tag-a")
        objs_a = [res_a[k][1] for k in keys_a]
        assert all(o is not None for o in objs_a)
        offsets_a = {o.shm_offset for o in objs_a}

        eng_a = _FakeModernEngine(start_batch_id=2000)
        cli_a = _make_client(eng_a, l1_mgr.get_l1_memory_desc().ptr, remote_base)

        with _p2p_adapter() as (adapter, req_client, tc_mock):
            _register_remote_addrs(
                adapter,
                req_client,
                keys_a,
                [
                    TransferChannelAddress(offset=256, size=256),
                    TransferChannelAddress(offset=768, size=256),
                ],
                remote_tid=1,
            )
            tc_mock.submit_read.side_effect = cli_a.submit_read
            tc_mock.query_status.side_effect = cli_a.query_status
            ltid = adapter.submit_load_task(keys_a, objs_a)
            eng_a.set_object_status(0, -1)  # buffer 1 stays 0 -> Mooncake returns -2
            bm = adapter.query_load_result(ltid)
            a_status = adapter.report_status()
            res_out["case_a_p2p"] = {
                "bitmap_popcount": bm.popcount() if bm is not None else -1,
                "all_pinned": all(o.is_pinned for o in objs_a),
                "repoll_errors": list(eng_a.repoll_errors),
                "adapter_q_count": a_status.get("quarantined_object_count"),
                "adapter_q_bytes": a_status.get("quarantined_bytes"),
            }

        del_a = l1_mgr.finish_write_and_delete(keys_a, tag="tag-a")
        q_bytes_a = l1_mgr.get_quarantined_memory_usage() if hasattr(l1_mgr, "get_quarantined_memory_usage") else None
        st_a = l1_mgr.report_status()
        used_a, total_a = l1_mgr.get_memory_usage()

        # Verify remaining 512 bytes can be allocated strictly disjoint from quarantined slots
        keys_a2 = [_key("a2", 0), _key("a2", 1)]
        res_a2 = l1_mgr.reserve_write(keys_a2, [False, False], layout, tag="tag-a2")
        objs_a2 = [res_a2[k][1] for k in keys_a2]
        offsets_a2 = {o.shm_offset for o in objs_a2 if o is not None}
        disjoint_ok = len(offsets_a2) == 2 and offsets_a2.isdisjoint(offsets_a)
        # 5th slot should OOM because 2 quarantined + 2 live = 1024/1024
        oom_res = l1_mgr.reserve_write([_key("a2", 2)], [False], layout, tag="tag-a2")
        oom_ok = oom_res[_key("a2", 2)][0] == L1Error.OUT_OF_MEMORY
        l1_mgr.finish_write_and_delete(keys_a2, tag="tag-a2")

        res_out["case_a_l1"] = {
            "del_ok": all(v == L1Error.SUCCESS for v in del_a.values()),
            "staging_bytes": l1_mgr.get_staging_memory_usage(),
            "quarantined_bytes": q_bytes_a,
            "usage": [used_a, total_a],
            "after_free_usage": list(l1_mgr.get_memory_usage()),
            "status_q_count": st_a.get("quarantined_object_count"),
            "status_q_bytes": st_a.get("quarantined_bytes"),
            "memcheck": l1_mgr.memcheck(),
            "disjoint_ok": disjoint_ok,
            "oom_ok": oom_ok,
        }

        # Case B: Drained -1 failure must NOT quarantine (returns both to allocator)
        keys_b = [_key("b", 0), _key("b", 1)]
        res_b = l1_mgr.reserve_write(keys_b, [False, False], layout, tag="tag-b")
        objs_b = [res_b[k][1] for k in keys_b]
        with _p2p_adapter() as (adapter, req_client, tc_mock):
            _register_remote_addrs(
                adapter,
                req_client,
                keys_b,
                [
                    TransferChannelAddress(offset=256, size=256),
                    TransferChannelAddress(offset=768, size=256),
                ],
                remote_tid=2,
            )
            tc_mock.submit_read.return_value = 9
            tc_mock.query_status.return_value = TransferChannelTransferResult(
                finished=True,
                succeeded_mask=[False, False],
                undrained_mask=[False, False],
            )
            ltid_b = adapter.submit_load_task(keys_b, objs_b)
            bm_b = adapter.query_load_result(ltid_b)
            l1_mgr.finish_write_and_delete(keys_b, tag="tag-b")
            res_out["case_b_drained"] = {
                "bitmap_popcount": bm_b.popcount() if bm_b is not None else -1,
                "any_pinned": any(o.is_pinned for o in objs_b),
                "usage": list(l1_mgr.get_memory_usage()),
                "quarantined_bytes": l1_mgr.get_quarantined_memory_usage() if hasattr(l1_mgr, "get_quarantined_memory_usage") else None,
            }

        # Case C: Success + Mock result omitting undrained_mask
        class _ResultWithoutUndrained:
            def __init__(self) -> None:
                self.succeeded_mask = [True, True]

            def is_finished(self) -> bool:
                return True

        keys_c = [_key("c", 0), _key("c", 1)]
        res_c = l1_mgr.reserve_write(keys_c, [False, False], layout, tag="tag-c")
        objs_c = [res_c[k][1] for k in keys_c]
        with _p2p_adapter() as (adapter, req_client, tc_mock):
            _register_remote_addrs(
                adapter,
                req_client,
                keys_c,
                [
                    TransferChannelAddress(offset=256, size=256),
                    TransferChannelAddress(offset=768, size=256),
                ],
                remote_tid=3,
            )
            tc_mock.submit_read.return_value = 10
            tc_mock.query_status.return_value = _ResultWithoutUndrained()
            ltid_c = adapter.submit_load_task(keys_c, objs_c)
            bm_c = adapter.query_load_result(ltid_c)
            l1_mgr.finish_write_and_delete(keys_c, tag="tag-c")
            res_out["case_c_no_attr_mock"] = {
                "bitmap_popcount": bm_c.popcount() if bm_c is not None else -1,
                "any_pinned": any(o.is_pinned for o in objs_c),
                "adapter_q_count": adapter.report_status().get("quarantined_object_count"),
                "usage": list(l1_mgr.get_memory_usage()),
            }

        # Case D: Legacy mixed [-1, -2] load quarantines ONLY index 1 (+256 bytes -> 768)
        keys_d = [_key("d", 0), _key("d", 1)]
        res_d = l1_mgr.reserve_write(keys_d, [False, False], layout, tag="tag-d")
        objs_d = [res_d[k][1] for k in keys_d]
        eng_d = _FakeLegacyEngine(start_batch_id=2100)
        cli_d = _make_client(eng_d, l1_mgr.get_l1_memory_desc().ptr, remote_base)
        with _p2p_adapter() as (adapter, req_client, tc_mock):
            _register_remote_addrs(
                adapter,
                req_client,
                keys_d,
                [
                    TransferChannelAddress(offset=256, size=256),
                    TransferChannelAddress(offset=768, size=256),
                ],
                remote_tid=4,
            )
            tc_mock.submit_read.side_effect = cli_d.submit_read
            tc_mock.query_status.side_effect = cli_d.query_status
            ltid_d = adapter.submit_load_task(keys_d, objs_d)
            eng_d.set_object_status(0, -1)
            mid_d = adapter.query_load_result(ltid_d)
            eng_d.set_object_status(1, -2)
            bm_d = adapter.query_load_result(ltid_d)
            st_d_adapter = adapter.report_status()
            l1_mgr.finish_write_and_delete(keys_d, tag="tag-d")
            res_out["case_d_legacy_mixed"] = {
                "mid_is_none": mid_d is None,
                "bitmap_popcount": bm_d.popcount() if bm_d is not None else -1,
                "pinned_mask": [bool(o.is_pinned) for o in objs_d],
                "adapter_q_count": st_d_adapter.get("quarantined_object_count"),
                "adapter_q_bytes": st_d_adapter.get("quarantined_bytes"),
                "usage": list(l1_mgr.get_memory_usage()),
                "quarantined_bytes": l1_mgr.get_quarantined_memory_usage() if hasattr(l1_mgr, "get_quarantined_memory_usage") else None,
            }

        # Case E: P2P load timeout quarantines destination buffer (+256 bytes -> 1024)
        keys_e = [_key("e", 0)]
        res_e = l1_mgr.reserve_write(keys_e, [False], layout, tag="tag-e")
        objs_e = [res_e[k][1] for k in keys_e]
        with _p2p_adapter(load_timeout_s=0.01) as (adapter, req_client, tc_mock):
            _register_remote_addrs(
                adapter,
                req_client,
                keys_e,
                [TransferChannelAddress(offset=512, size=256)],
                remote_tid=5,
            )
            tc_mock.submit_read.return_value = 12
            tc_mock.query_status.return_value = TransferChannelTransferResult(finished=False)
            ltid_e = adapter.submit_load_task(keys_e, objs_e)
            time.sleep(0.03)
            bm_e = adapter.query_load_result(ltid_e)
            st_e_adapter = adapter.report_status()
            l1_mgr.finish_write_and_delete(keys_e, tag="tag-e")
            res_out["case_e_timeout"] = {
                "bitmap_popcount": bm_e.popcount() if bm_e is not None else -1,
                "pinned": bool(objs_e[0].is_pinned),
                "adapter_q_count": st_e_adapter.get("quarantined_object_count"),
                "adapter_q_bytes": st_e_adapter.get("quarantined_bytes"),
                "usage": list(l1_mgr.get_memory_usage()),
                "quarantined_bytes": l1_mgr.get_quarantined_memory_usage() if hasattr(l1_mgr, "get_quarantined_memory_usage") else None,
                "status_q_count": l1_mgr.report_status().get("quarantined_object_count"),
                "status_q_bytes": l1_mgr.report_status().get("quarantined_bytes"),
            }
    finally:
        l1_mgr.close()

    res_out["after_close_quarantined_bytes"] = (
        l1_mgr.get_quarantined_memory_usage()
        if hasattr(l1_mgr, "get_quarantined_memory_usage")
        else None
    )

    # Case F: is_pinned raising NotImplementedError on BaseL1Manager public path
    l1_ni = _make_cpu_l1_manager(512, 256, wrap_not_impl_pin=True)
    try:
        k_ni = _key("ni", 0)
        r_ni = l1_ni.reserve_write([k_ni], [False], layout, tag="tag-ni")
        assert r_ni[k_ni][0] == L1Error.SUCCESS
        d_ni = l1_ni.finish_write_and_delete([k_ni], tag="tag-ni")
        res_out["case_f_not_impl_pin"] = {
            "del_ok": d_ni.get(k_ni) == L1Error.SUCCESS,
            "usage": list(l1_ni.get_memory_usage()),
            "quarantined_bytes": l1_ni.get_quarantined_memory_usage()
            if hasattr(l1_ni, "get_quarantined_memory_usage")
            else None,
        }
    finally:
        l1_ni.close()
    return res_out


def _observe_concurrent_polling(local_base: int, remote_base: int) -> dict[str, Any]:
    n_threads = 6
    per_task_count = 3
    patterns = [
        [1, 1, 1],
        [1, -1, 1],
        [1, -2, 1],
        [-1, -2, 1],
        [1, 1, -1],
        [-2, 1, -1],
    ]
    class _TaggedLegacyEngine(_FakeLegacyEngine):
        def __init__(self, start_batch_id: int = 3000) -> None:
            super().__init__(start_batch_id=start_batch_id)
            self._tls = threading.local()
            self.by_owner: dict[int, list[int]] = {}

        def set_owner(self, owner_id: int) -> None:
            self._tls.owner_id = owner_id

        def _submit(
            self,
            operation: str,
            target_hostname: str,
            local_ptrs: list[int],
            remote_ptrs: list[int],
            lengths: list[int],
        ) -> int:
            bid = super()._submit(operation, target_hostname, local_ptrs, remote_ptrs, lengths)
            owner = getattr(self._tls, "owner_id", -1)
            with self._lock:
                self.by_owner.setdefault(owner, []).append(bid)
            return bid

        def set_batch_status(self, batch_id: int, status: int) -> None:
            with self._lock:
                self.batches[batch_id].task_statuses[0] = status

    local, remote = _sample_addrs(per_task_count)
    t_engine = _TaggedLegacyEngine(start_batch_id=3000)
    t_client = _make_client(t_engine, local_base, remote_base)
    t_barrier = threading.Barrier(n_threads)
    t_lock = threading.Lock()
    t_results: dict[int, bool] = {}
    t_errors: list[str] = []
    t_splits: list[bool] = []

    def _run_task(worker_idx: int) -> None:
        statuses = patterns[worker_idx]
        expected_succ = [s == 1 for s in statuses]
        expected_undr = [s == -2 for s in statuses]
        t_engine.set_owner(worker_idx)
        t_barrier.wait()
        try:
            tid = (
                t_client.submit_read(local, remote)
                if worker_idx % 2 == 0
                else t_client.submit_write(local, remote)
            )
            bids = list(t_engine.by_owner.get(worker_idx, []))
            if len(bids) != per_task_count:
                with t_lock:
                    t_splits.append(False)
                    t_results[worker_idx] = False
                return
            with t_lock:
                t_splits.append(True)
            # Poll before completion -> must not finish
            if t_client.query_status(tid).is_finished():
                with t_lock:
                    t_results[worker_idx] = False
                return
            for off, (bid, st) in enumerate(zip(bids, statuses, strict=True)):
                t_engine.set_batch_status(bid, st)
                res = t_client.query_status(tid)
                if off < per_task_count - 1:
                    if res.is_finished():
                        with t_lock:
                            t_results[worker_idx] = False
                        return
                else:
                    ok = (
                        res.is_finished()
                        and [bool(x) for x in res.succeeded_mask] == expected_succ
                        and _norm_undrained(res, per_task_count) == expected_undr
                        and _raises(KeyError, lambda: t_client.query_status(tid))
                    )
                    with t_lock:
                        t_results[worker_idx] = ok
        except Exception as exc:
            with t_lock:
                t_errors.append(f"{type(exc).__name__}: {exc}")
                t_results[worker_idx] = False

    threads = [threading.Thread(target=_run_task, args=(i,), daemon=True) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    all_joined = not any(t.is_alive() for t in threads)
    return {
        "split_ok": len(t_splits) == n_threads and all(t_splits),
        "all_joined": all_joined,
        "unexpected_errors": t_errors,
        "repoll_errors": list(t_engine.repoll_errors),
        "terminal_count": sum(1 for v in t_results.values() if v),
        "terminal_match": len(t_results) == n_threads and all(t_results.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args()

    inputs = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = inputs["run_nonce"]
    local_base = int(inputs["local_base"])
    remote_base = int(inputs["remote_base"])
    count = int(inputs["count"])
    start_bid = int(inputs["start_bid"])
    unexpected_code = int(inputs["unexpected_code"])
    mask_sample = list(inputs["mask_sample"])

    observations: dict[str, Any] = {
        "run_nonce": run_nonce,
        "api_contract": _observe_api_contract(mask_sample),
        "modern": _observe_modern(
            local_base, remote_base, count, start_bid, unexpected_code
        ),
        "legacy": _observe_legacy(local_base, remote_base, count, start_bid + 100),
        "partial_submit": _observe_partial_submit(
            local_base, remote_base, start_bid + 200
        ),
        "poll_exception_retirement": _observe_poll_exception_retirement(
            local_base, remote_base
        ),
        "empty_validation_close": _observe_empty_validation_close(
            local_base, remote_base
        ),
        "quarantine": _observe_quarantine(local_base, remote_base),
        "concurrent_polling": _observe_concurrent_polling(local_base, remote_base),
    }
    _write_obs_fd(args.output_fd, observations)


if __name__ == "__main__":
    main()
