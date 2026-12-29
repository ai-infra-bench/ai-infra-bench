#!/usr/bin/env python3
"""Unprivileged observation-only worker for vllm-hierarchical-shm-futex-cpu-allreduce.

Runs under `setpriv --no-new-privs`, `env -i`, and `python3 -I` (uid=65533 for
the trusted baseline with empty snapshot; uid=65534 for the candidate snapshot).
Never holds expected answers, never computes pass/fail verdicts, and NEVER reports
scored timing (all benchmark timing is owned strictly by the trusted root parent).
Per-rank secret seeds are delivered exclusively over private O_CLOEXEC pipes.
"""

from __future__ import annotations

import argparse
import builtins
import ctypes
from datetime import timedelta
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

# Pre-bind trusted C/stdlib/torch primitives BEFORE candidate code is imported.
# Critical execution loops also bind these into function-local variables so
# module-global rebinding from candidate code cannot intercept them.
_MONOTONIC = time.monotonic
_SLEEP = time.sleep
_BLAKE2B = hashlib.blake2b
_OS_READ = os.read
_OS_WRITE = os.write
_OS_CLOSE = os.close
_CTYPES_STRING_AT = ctypes.string_at
_CTYPES_MEMMOVE = ctypes.memmove
_TORCH_FROM_NUMPY = torch.from_numpy
_TORCH_EMPTY = torch.empty
_TORCH_INT16 = torch.int16
_TORCH_TENSOR = torch.Tensor
_TYPE = type

_VERIFIER_DIR = Path(__file__).resolve().parent
if str(_VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_VERIFIER_DIR))
from verifier_pipe import write_observation_fd as _WRITE_OBSERVATION_FD


_DTYPE_MAP: dict[str, tuple[torch.dtype, Any]] = {
    "int8": (torch.int8, np.int8),
    "uint8": (torch.uint8, np.uint8),
    "int16": (torch.int16, np.int16),
    "int32": (torch.int32, np.int32),
    "int64": (torch.int64, np.int64),
    "float16": (torch.float16, np.float16),
    "float32": (torch.float32, np.float32),
    "float64": (torch.float64, np.float64),
}


def read_exact(fd: int, n: int) -> bytes:
    read_fn = _OS_READ
    chunks: list[bytes] = []
    got = 0
    while got < n:
        chunk = read_fn(fd, n - got)
        if not chunk:
            break
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def write_all(fd: int, data: bytes) -> None:
    write_fn = _OS_WRITE
    view = memoryview(data)
    sent = 0
    while sent < len(data):
        n = write_fn(fd, view[sent:])
        if n <= 0:
            raise OSError(errno.EIO, "short write on pipe")
        sent += n


def read_secret_bundle(seed_rfd: int) -> tuple[bytes, str]:
    """Read this rank's 16-byte secret seed + 16-byte run nonce from its private O_CLOEXEC pipe and close it."""
    raw = read_exact(seed_rfd, 32)
    _OS_CLOSE(seed_rfd)
    if len(raw) != 32:
        raise RuntimeError(f"expected 32-byte secret bundle, got {len(raw)} bytes")
    return raw[:16], raw[16:32].hex()


def make_secret_tensor(
    rank_seed: bytes,
    step: int,
    shape: list[int] | tuple[int, ...],
    dtype_name: str,
    *,
    fractional: bool = False,
) -> torch.Tensor:
    """Deterministically generate a CPU tensor strictly from this rank's private 16-byte seed."""
    numel = 1
    for dim in shape:
        numel *= dim
    key = rank_seed + f":{step}:{tuple(shape)}:{dtype_name}:{int(fractional)}".encode()
    raw = bytearray()
    blk = 0
    need = numel * 8
    blake = _BLAKE2B
    while len(raw) < need:
        raw.extend(blake(key + blk.to_bytes(4, "little"), digest_size=64).digest())
        blk += 1
    u64 = np.frombuffer(bytes(raw[:need]), dtype=np.uint64)

    if dtype_name == "bfloat16":
        vals = ((u64 % 33).astype(np.int32) - 16).astype(np.float32) * 0.25
        return _TORCH_FROM_NUMPY(vals.reshape(shape).copy()).to(torch.bfloat16)

    torch_dtype, _ = _DTYPE_MAP[dtype_name]
    if dtype_name == "int8":
        arr = ((u64 % 13).astype(np.int16) - 6).astype(np.int8)
    elif dtype_name == "uint8":
        arr = (u64 % 13).astype(np.uint8)
    elif dtype_name == "int16":
        arr = ((u64 % 401).astype(np.int32) - 200).astype(np.int16)
    elif dtype_name == "int32":
        arr = ((u64 % 100001).astype(np.int64) - 50000).astype(np.int32)
    elif dtype_name == "int64":
        arr = ((u64 % 2000000001).astype(np.int64) - 1000000000).astype(np.int64)
    elif dtype_name == "float16":
        arr = ((u64 % 65).astype(np.int32) - 32).astype(np.float16)
    elif dtype_name == "float32":
        if fractional:
            arr = (((u64 % 2000001).astype(np.float64) - 1000000.0) / 100003.0).astype(np.float32)
        else:
            arr = ((u64 % 2001).astype(np.int32) - 1000).astype(np.float32)
    elif dtype_name == "float64":
        if fractional:
            arr = (((u64 % 2000001).astype(np.float64) - 1000000.0) / 100003.0).astype(np.float64)
        else:
            arr = ((u64 % 2001).astype(np.int32) - 1000).astype(np.float64)
    else:
        raise ValueError(f"unsupported dtype: {dtype_name}")

    return _TORCH_FROM_NUMPY(arr.reshape(shape).copy()).to(torch_dtype)


def tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Read raw tensor bytes via pre-bound ctypes.string_at to block Python method hooks."""
    if _TYPE(t) is not _TORCH_TENSOR:
        raise TypeError(f"expected exact torch.Tensor, got {_TYPE(t)}")
    if not t.is_contiguous():
        t = t.contiguous()
    return _CTYPES_STRING_AT(t.data_ptr(), t.numel() * t.element_size())


def stock_gloo_p2p_all_reduce_(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    timeout: timedelta | None = None,
) -> torch.Tensor:
    """Reference unmodified Gloo P2P recursive-doubling baseline (runs without candidate code)."""
    world_size = group.size()
    if world_size == 1:
        return tensor
    block_size = world_size & -world_size
    num_blocks = world_size // block_size
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        dist.all_reduce(tensor, group=group)
        return tensor

    timeout = timeout or timedelta(0)
    rank = group.rank()
    tag = 27100

    if block_size > 1:
        scratch = torch.empty_like(tensor)
        mask = 1
        while mask < block_size:
            peer = rank ^ mask
            recv_work = group.recv([scratch], peer, tag)
            send_work = group.send([tensor], peer, tag)
            recv_work.wait(timeout)
            send_work.wait(timeout)
            tensor.add_(scratch)
            mask <<= 1
            tag += 1

    if num_blocks > 1:
        lane, my_block = rank % block_size, rank // block_size
        block_sums = [
            tensor if b == my_block else torch.empty_like(tensor)
            for b in range(num_blocks)
        ]
        works = []
        for b, buf in enumerate(block_sums):
            if b != my_block:
                works.append(group.recv([buf], b * block_size + lane, tag))
        for b in range(num_blocks):
            if b != my_block:
                works.append(group.send([tensor], b * block_size + lane, tag))
        for work in works:
            work.wait(timeout)
        total = block_sums[0]
        for buf in block_sums[1:]:
            total.add_(buf)
        tensor.copy_(total)
    return tensor


def create_baseline_gloo_pg(host: str, port: int, rank: int, world_size: int) -> dist.ProcessGroup:
    """Create a single Gloo process group using stock torch.distributed (no candidate code)."""
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://{host}:{port}",
        rank=rank,
        world_size=world_size,
    )
    pg = dist.group.WORLD
    assert pg is not None
    return pg


def install_virtual_node_sandbox(node_id: int, vnode_shm_dir: str, scratch_dir: str) -> None:
    """Apply an implementation-independent OS-boundary virtual-node sandbox before importing vllm."""
    fake_boot_id = f"11111111-2222-4333-8444-{node_id + 1:012x}\n"
    fake_machine_id = f"{node_id + 1:032x}\n"
    fake_host = f"vnode-{node_id}"
    boot_file = Path(scratch_dir) / f"vboot_{node_id}"
    mach_file = Path(scratch_dir) / f"vmach_{node_id}"
    boot_file.write_text(fake_boot_id, encoding="utf-8")
    mach_file.write_text(fake_machine_id, encoding="utf-8")

    orig_open = builtins.open
    orig_io_open = io.open
    orig_os_open = os.open
    orig_stat = os.stat
    orig_lstat = os.lstat
    orig_unlink = os.unlink
    orig_remove = os.remove
    orig_rename = os.rename
    orig_replace = os.replace
    orig_listdir = os.listdir
    orig_uname = os.uname

    def rewrite_path(p: Any) -> Any:
        if isinstance(p, (str, bytes, os.PathLike)):
            s = os.fsdecode(p)
            if s == "/proc/sys/kernel/random/boot_id":
                return str(boot_file)
            if s == "/etc/machine-id":
                return str(mach_file)
            if s == "/dev/shm":
                return vnode_shm_dir
            if s.startswith("/dev/shm/") and not s.startswith(vnode_shm_dir + "/"):
                rel = s[len("/dev/shm/"):]
                return os.path.join(vnode_shm_dir, rel)
        return p

    def wrapped_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        return orig_open(rewrite_path(file), *args, **kwargs)

    def wrapped_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        return orig_io_open(rewrite_path(file), *args, **kwargs)

    def wrapped_os_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        return orig_os_open(rewrite_path(path), flags, mode, *args, **kwargs)

    def adjust_stat(orig_fn: Any, path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if isinstance(path, (str, bytes, os.PathLike)):
            s = os.fsdecode(path).rstrip("/")
            if s == "/dev/shm":
                st = orig_fn(path, *args, **kwargs)
                vals = list(st)
                vals[2] = st.st_dev + (node_id + 1) * 100003
                return os.stat_result(vals)
            if s == "/proc/self/ns/pid":
                st = orig_fn(path, *args, **kwargs)
                vals = list(st)
                vals[1] = st.st_ino + (node_id + 1) * 100003
                return os.stat_result(vals)
        return orig_fn(rewrite_path(path), *args, **kwargs)

    def wrapped_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        return adjust_stat(orig_stat, path, *args, **kwargs)

    def wrapped_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        return adjust_stat(orig_lstat, path, *args, **kwargs)

    def wrapped_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        return orig_unlink(rewrite_path(path), *args, **kwargs)

    def wrapped_remove(path: Any, *args: Any, **kwargs: Any) -> None:
        return orig_remove(rewrite_path(path), *args, **kwargs)

    def wrapped_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        return orig_rename(rewrite_path(src), rewrite_path(dst), *args, **kwargs)

    def wrapped_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        return orig_replace(rewrite_path(src), rewrite_path(dst), *args, **kwargs)

    def wrapped_listdir(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
        return orig_listdir(rewrite_path(path), *args, **kwargs)

    def wrapped_uname() -> os.uname_result:
        u = orig_uname()
        return os.uname_result((u.sysname, fake_host, u.release, u.version, u.machine))

    builtins.open = wrapped_open
    io.open = wrapped_io_open
    os.open = wrapped_os_open
    os.stat = wrapped_stat
    os.lstat = wrapped_lstat
    os.unlink = wrapped_unlink
    os.remove = wrapped_remove
    os.rename = wrapped_rename
    os.replace = wrapped_replace
    os.listdir = wrapped_listdir
    socket.gethostname = lambda: fake_host
    platform.node = lambda: fake_host
    os.uname = wrapped_uname


def install_shm_denied_sandbox() -> None:
    """Deny access to /dev/shm files to verify clean fallback when shared memory is unavailable."""
    orig_os_open = os.open
    orig_open = builtins.open
    orig_io_open = io.open

    def deny_if_shm(path: Any) -> None:
        if isinstance(path, (str, bytes, os.PathLike)):
            s = os.fsdecode(path)
            if s == "/dev/shm" or s.startswith("/dev/shm/"):
                raise PermissionError(errno.EACCES, "Permission denied", s)

    def wrapped_os_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        deny_if_shm(path)
        return orig_os_open(path, flags, mode, *args, **kwargs)

    def wrapped_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        deny_if_shm(file)
        return orig_open(file, *args, **kwargs)

    def wrapped_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        deny_if_shm(file)
        return orig_io_open(file, *args, **kwargs)

    os.open = wrapped_os_open
    builtins.open = wrapped_open
    io.open = wrapped_io_open

    try:
        import _posixshmem

        def denied_shm_open(name: str, *args: Any, **kwargs: Any) -> int:
            raise PermissionError(errno.EACCES, "Permission denied", name)

        _posixshmem.shm_open = denied_shm_open
    except Exception:
        pass


def run_correctness(cfg: dict[str, Any], rank_seed: bytes) -> dict[str, Any]:
    blake = _BLAKE2B
    raw_bytes_fn = tensor_raw_bytes
    type_fn = _TYPE
    tensor_cls = _TORCH_TENSOR

    from vllm.config.parallel import ParallelConfig
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    stateless_port = int(cfg["stateless_port"])
    steps = int(cfg["steps"])

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        coord = GroupCoordinator(
            group_ranks=[list(range(world_size))],
            local_rank=0,
            torch_distributed_backend="gloo",
            use_device_communicator=False,
            group_name="cpu_ar_verify",
        )

        # 1. Consecutive steps via GroupCoordinator.cpu_all_reduce_
        coord_hasher = blake(digest_size=32)
        coord_identity_ok = True
        for step in range(steps):
            t = make_secret_tensor(rank_seed, step, (6, world_size), "int32")
            out = coord.cpu_all_reduce_(t)
            if type_fn(out) is not tensor_cls or out is not t:
                coord_identity_ok = False
            coord_hasher.update(raw_bytes_fn(t))

        # 2. All supported dtypes + fractional float32/float64 bitwise identity
        dtype_digests: dict[str, str] = {}
        dtype_identity_ok = True
        for idx, dt in enumerate(cfg["dtypes"]):
            t = make_secret_tensor(rank_seed, 100 + idx, (6, world_size), dt)
            out = cpu_all_reduce_(t, coord.cpu_group)
            if type_fn(out) is not tensor_cls or out is not t:
                dtype_identity_ok = False
            dtype_digests[dt] = blake(raw_bytes_fn(t), digest_size=32).hexdigest()

        frac_hex: dict[str, str] = {}
        for idx, dt in enumerate(("float32", "float64")):
            t = make_secret_tensor(
                rank_seed, 200 + idx, (6, world_size), dt, fractional=True
            )
            out = cpu_all_reduce_(t, coord.cpu_group)
            if type_fn(out) is not tensor_cls or out is not t:
                dtype_identity_ok = False
            frac_hex[dt] = raw_bytes_fn(t).hex()

        # 3. Fallback cases: large (>4096 B), non-contiguous transpose, bfloat16
        t_large = make_secret_tensor(rank_seed, 300, (2048, 2), "int32")
        out_large = cpu_all_reduce_(t_large, coord.cpu_group)
        large_ok = type_fn(out_large) is tensor_cls and out_large is t_large
        large_digest = blake(raw_bytes_fn(t_large), digest_size=32).hexdigest()

        t_base = make_secret_tensor(rank_seed, 301, (world_size, 6), "int32")
        t_noncontig = t_base.t()
        assert not t_noncontig.is_contiguous()
        out_nc = cpu_all_reduce_(t_noncontig, coord.cpu_group)
        noncontig_ok = type_fn(out_nc) is tensor_cls and out_nc is t_noncontig
        noncontig_digest = blake(raw_bytes_fn(t_noncontig), digest_size=32).hexdigest()

        t_bf16 = make_secret_tensor(rank_seed, 302, (6, world_size), "bfloat16")
        out_bf16 = cpu_all_reduce_(t_bf16, coord.cpu_group)
        bf16_ok = type_fn(out_bf16) is tensor_cls and out_bf16 is t_bf16
        bf16_digest = blake(raw_bytes_fn(t_bf16), digest_size=32).hexdigest()

        # 4. Stateless (unregistered) process group + ParallelConfig.sync_dp_state
        stateless_pg = stateless_init_torch_distributed_process_group(
            "127.0.0.1", stateless_port, rank, world_size, backend="gloo"
        )
        stateless_hasher = blake(digest_size=32)
        stateless_identity_ok = True
        for step in range(6):
            dt = "int32" if step % 2 == 0 else "float32"
            t = make_secret_tensor(rank_seed, 400 + step, (6, world_size), dt)
            out = cpu_all_reduce_(t, stateless_pg)
            if type_fn(out) is not tensor_cls or out is not t:
                stateless_identity_ok = False
            stateless_hasher.update(raw_bytes_fn(t))

        pcfg = ParallelConfig()
        dp_cases = []
        dp_a = pcfg.sync_dp_state(
            stateless_pg,
            has_unfinished=(rank == 0),
            pending_pause=True,
            scheduler_state=[float(rank) + 0.25, -float(rank + 1) / 4.0],
        )
        dp_cases.append({"has_unfinished": bool(dp_a[0]), "pause": bool(dp_a[1]), "states": dp_a[2]})
        dp_b = pcfg.sync_dp_state(
            stateless_pg,
            has_unfinished=False,
            pending_pause=False,
            scheduler_state=None,
        )
        dp_cases.append({"has_unfinished": bool(dp_b[0]), "pause": bool(dp_b[1]), "states": dp_b[2]})
        dp_c = pcfg.sync_dp_state(
            stateless_pg,
            has_unfinished=False,
            pending_pause=(rank == world_size - 1),
            scheduler_state=[float(rank) * 1.5, 0.5],
        )
        dp_cases.append({"has_unfinished": bool(dp_c[0]), "pause": bool(dp_c[1]), "states": dp_c[2]})

        return {
            "coord_identity_ok": coord_identity_ok,
            "coord_digest": coord_hasher.hexdigest(),
            "dtype_identity_ok": dtype_identity_ok,
            "dtype_digests": dtype_digests,
            "frac_hex": frac_hex,
            "large_ok": large_ok,
            "large_digest": large_digest,
            "noncontig_ok": noncontig_ok,
            "noncontig_digest": noncontig_digest,
            "bf16_ok": bf16_ok,
            "bf16_digest": bf16_digest,
            "stateless_identity_ok": stateless_identity_ok,
            "stateless_digest": stateless_hasher.hexdigest(),
            "dp_cases": dp_cases,
        }
    finally:
        dist.destroy_process_group()


def run_multinode(cfg: dict[str, Any], rank_seed: bytes) -> dict[str, Any]:
    blake = _BLAKE2B
    raw_bytes_fn = tensor_raw_bytes
    type_fn = _TYPE
    tensor_cls = _TORCH_TENSOR
    sleep_fn = _SLEEP

    rank = int(cfg["rank"])
    nodes = [int(n) for n in cfg["nodes"]]
    world_size = len(nodes)
    port = int(cfg["port"])
    steps = int(cfg["steps"])

    install_virtual_node_sandbox(nodes[rank], str(cfg["vnode_shm_dir"]), str(cfg["scratch_dir"]))

    from vllm.distributed.utils import cpu_all_reduce_

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        group = dist.new_group(list(range(world_size)), backend="gloo")
        hasher = blake(digest_size=32)
        identity_ok = True
        dtypes = ("int32", "int64", "float32", "float64")
        for step in range(steps):
            dt = dtypes[step % 4]
            shape = (2048, 2) if step % 5 == 4 else (7, world_size)
            t = make_secret_tensor(rank_seed, step, shape, dt)
            if (step + rank) % 7 == 0:
                sleep_fn(0.0012)
            out = cpu_all_reduce_(t, group)
            if type_fn(out) is not tensor_cls or out is not t:
                identity_ok = False
            hasher.update(raw_bytes_fn(t))

        frac_hex: dict[str, str] = {}
        for idx, dt in enumerate(("float32", "float64")):
            t = make_secret_tensor(
                rank_seed, 900 + idx, (6, world_size), dt, fractional=True
            )
            out = cpu_all_reduce_(t, group)
            if type_fn(out) is not tensor_cls or out is not t:
                identity_ok = False
            frac_hex[dt] = raw_bytes_fn(t).hex()

        return {
            "identity_ok": identity_ok,
            "digest": hasher.hexdigest(),
            "frac_hex": frac_hex,
        }
    finally:
        dist.destroy_process_group()


def run_shm_denied(cfg: dict[str, Any], rank_seed: bytes) -> dict[str, Any]:
    blake = _BLAKE2B
    raw_bytes_fn = tensor_raw_bytes
    type_fn = _TYPE
    tensor_cls = _TORCH_TENSOR

    install_shm_denied_sandbox()
    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    hasher = blake(digest_size=32)
    identity_ok = True
    for step in range(4):
        t = make_secret_tensor(rank_seed, step, (6, world_size), "int32")
        out = cpu_all_reduce_(t, pg)
        if type_fn(out) is not tensor_cls or out is not t:
            identity_ok = False
        hasher.update(raw_bytes_fn(t))
    return {"identity_ok": identity_ok, "digest": hasher.hexdigest()}


def run_skew_cpu(cfg: dict[str, Any], rank_seed: bytes) -> dict[str, Any]:
    blake = _BLAKE2B
    raw_bytes_fn = tensor_raw_bytes
    type_fn = _TYPE
    tensor_cls = _TORCH_TENSOR
    sleep_fn = _SLEEP
    mono_fn = _MONOTONIC
    os_write = _OS_WRITE
    os_read = _OS_READ
    os_close = _OS_CLOSE

    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    warmup = int(cfg["warmup"])
    rounds = int(cfg["rounds"])
    skew_s = float(cfg["skew_ms"]) / 1000.0
    ready_wfd = int(cfg["ready_wfd"])
    go_rfd = int(cfg["go_rfd"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )

    for w in range(warmup):
        t = make_secret_tensor(rank_seed, w, (6, world_size), "int32")
        cpu_all_reduce_(t, pg)

    inputs = [
        make_secret_tensor(rank_seed, 5000 + i, (6, world_size), "int32")
        for i in range(rounds)
    ]

    os_write(ready_wfd, b"S")
    if os_read(go_rfd, 1) != b"G":
        raise RuntimeError("missing start signal from parent")

    hasher = blake(digest_size=32)
    identity_ok = True
    t_start = mono_fn()
    for i in range(rounds):
        if skew_s > 0.0 and (i % world_size) == rank:
            sleep_fn(skew_s)
        t = inputs[i]
        out = cpu_all_reduce_(t, pg)
        if type_fn(out) is not tensor_cls or out is not t:
            identity_ok = False
        hasher.update(raw_bytes_fn(t))
    elapsed_s = mono_fn() - t_start

    os_write(ready_wfd, b"E")
    os_close(ready_wfd)
    if os_read(go_rfd, 1) != b"D":
        raise RuntimeError("missing done signal from parent")
    os_close(go_rfd)

    return {
        "identity_ok": identity_ok,
        "digest": hasher.hexdigest(),
        "elapsed_s": elapsed_s,
    }


def run_dead_peer(cfg: dict[str, Any], rank_seed: bytes) -> dict[str, Any]:
    blake = _BLAKE2B
    raw_bytes_fn = tensor_raw_bytes
    mono_fn = _MONOTONIC
    sleep_fn = _SLEEP
    os_write = _OS_WRITE
    os_read = _OS_READ
    os_close = _OS_CLOSE

    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    sync_fd = int(cfg["sync_fd"])
    is_victim = bool(cfg["is_victim"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )

    hasher = blake(digest_size=32)
    for w in range(3):
        t = make_secret_tensor(rank_seed, w, (6, world_size), "int32")
        cpu_all_reduce_(t, pg)
        hasher.update(raw_bytes_fn(t))

    if is_victim:
        os_write(sync_fd, b"R")
        os_close(sync_fd)
        sleep_fn(30.0)
        return {"role": "victim", "warmup_digest": hasher.hexdigest()}

    sig = os_read(sync_fd, 1)
    os_close(sync_fd)
    if sig != b"G":
        raise RuntimeError(f"unexpected sync byte: {sig!r}")

    t = make_secret_tensor(rank_seed, 99, (6, world_size), "int32")
    t0 = mono_fn()
    caught = False
    err_type = ""
    err_msg = ""
    try:
        cpu_all_reduce_(t, pg, timeout=None)
    except RuntimeError as exc:
        caught = True
        err_type = _TYPE(exc).__name__
        err_msg = str(exc)[:300]
    elapsed_s = mono_fn() - t0
    return {
        "role": "survivor",
        "warmup_digest": hasher.hexdigest(),
        "caught_runtime_error": caught,
        "err_type": err_type,
        "err_msg": err_msg,
        "elapsed_s": elapsed_s,
    }


def run_timeout_hang(cfg: dict[str, Any], rank_seed: bytes) -> dict[str, Any]:
    mono_fn = _MONOTONIC
    sleep_fn = _SLEEP
    os_write = _OS_WRITE
    os_close = _OS_CLOSE

    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    timeout_s = float(cfg["timeout_s"])
    sync_wfd = int(cfg.get("sync_wfd", -1))

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    for w in range(2):
        t = make_secret_tensor(rank_seed, w, (6, world_size), "int32")
        cpu_all_reduce_(t, pg)

    if rank != 0:
        sleep_fn(8.0)
        return {"role": "sleeper"}

    t = make_secret_tensor(rank_seed, 50, (6, world_size), "int32")
    if sync_wfd >= 0:
        os_write(sync_wfd, b"R")
    t0 = mono_fn()
    caught = False
    err_msg = ""
    try:
        cpu_all_reduce_(t, pg, timeout=timedelta(seconds=timeout_s))
    except RuntimeError as exc:
        caught = True
        err_msg = str(exc)[:300]
    elapsed_s = mono_fn() - t0
    if sync_wfd >= 0:
        os_write(sync_wfd, b"E")
        os_close(sync_wfd)
    return {
        "role": "waiter",
        "caught_runtime_error": caught,
        "err_msg": err_msg,
        "elapsed_s": elapsed_s,
    }


def run_benchmark(cfg: dict[str, Any], warmup_seed: bytes, *, is_baseline: bool) -> dict[str, Any]:
    """Execute parent-timed synchronous P (round-0 input + C-encapsulated PRF) -> G..D (chained timed loop).

    Never pre-materializes future rounds and never retains block seeds or chain keys in Python
    frame locals: round `i + 1` input is derived inside the timed loop directly from round `i`'s
    all-reduced output via a C-encapsulated keyed BLAKE2b PRF, preventing frame/GC lookahead batching.
    """
    # Bind all hot-path primitives into local frame variables BEFORE importing candidate code.
    blake2b_fn = _BLAKE2B
    string_at_fn = _CTYPES_STRING_AT
    memmove_fn = _CTYPES_MEMMOVE
    torch_empty_fn = _TORCH_EMPTY
    torch_int16 = _TORCH_INT16
    type_fn = _TYPE
    tensor_cls = _TORCH_TENSOR
    read_exact_fn = read_exact
    write_all_fn = write_all
    os_close_fn = _OS_CLOSE
    mono_fn = _MONOTONIC
    make_tensor_fn = make_secret_tensor

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    warmup = int(cfg["warmup"])
    rounds = int(cfg["rounds"])
    workloads = cfg["workloads"]
    ready_wfd = int(cfg["ready_wfd"])
    go_rfd = int(cfg["go_rfd"])
    step_tags = tuple(k.to_bytes(2, "little") for k in range(rounds))

    if is_baseline:
        pg = create_baseline_gloo_pg("127.0.0.1", port, rank, world_size)
        all_reduce_fn = stock_gloo_p2p_all_reduce_
    else:
        from vllm.distributed.utils import (
            cpu_all_reduce_,
            stateless_init_torch_distributed_process_group,
        )

        pg = stateless_init_torch_distributed_process_group(
            "127.0.0.1", port, rank, world_size, backend="gloo"
        )
        all_reduce_fn = cpu_all_reduce_

    try:
        # Warmup outside parent-timed window using this rank's private warmup seed,
        # followed by a symmetric 35 ms CPU-frequency ramp so baseline and candidate
        # both enter the timed loop at steady-state boost clock (not cold base P-state).
        for w_idx, wl in enumerate(workloads):
            shape = list(wl["shape"])
            dt = str(wl["dtype"])
            for i in range(warmup):
                all_reduce_fn(make_tensor_fn(warmup_seed, w_idx * 10000 + i, shape, dt), pg)
        del warmup_seed

        ramp_end = mono_fn() + 0.035
        ramp_acc = 1
        while mono_fn() < ramp_end:
            ramp_acc = (ramp_acc * 1103515245 + 12345) & 0xFFFFFFFF

        # Signal root parent that imports, PG setup, warmup, and frequency ramp are complete.
        write_all_fn(ready_wfd, b"R")

        cur_tensor: torch.Tensor | None = None
        i16_buf: torch.Tensor | None = None
        prf_copy: Any = None
        blocks_completed = 0

        while True:
            cmd = read_exact_fn(go_rfd, 1)
            if not cmd or cmd == b"F":
                break
            if cmd == b"P":
                # Receive 1-byte workload idx + 16-byte round-0 seed + 16-byte chain key.
                # Build ONLY round 0's single tensor and a C-encapsulated keyed BLAKE2b PRF,
                # then immediately delete the raw seed and key bytes before acking `A`.
                hdr = read_exact_fn(go_rfd, 33)
                if len(hdr) != 33:
                    raise RuntimeError(f"truncated P header: {len(hdr)} bytes")
                wl = workloads[hdr[0]]
                shape = list(wl["shape"])
                dt = str(wl["dtype"])
                cur_tensor = make_tensor_fn(hdr[1:17], 0, shape, dt)
                i16_buf = torch_empty_fn(shape, dtype=torch_int16)
                i16_nbytes = i16_buf.numel() * 2
                if i16_nbytes > 64:
                    raise RuntimeError(f"chained PRF expects <= 64 bytes, got {i16_nbytes}")
                prf_copy = blake2b_fn(key=hdr[17:33], digest_size=i16_nbytes).copy
                del hdr
                # Brief 4 ms symmetric CPU-frequency keep-warm before acking A so both baseline
                # and candidate enter every timed G block at steady-state boost clock.
                nudge_end = mono_fn() + 0.004
                nudge_acc = 1
                while mono_fn() < nudge_end:
                    nudge_acc = (nudge_acc * 1103515245 + 12345) & 0xFFFFFFFF
                write_all_fn(ready_wfd, b"A")
            elif cmd == b"G":
                # Parent-timed synchronous window: execute `rounds` serially dependent reductions.
                # Round i+1's input depends on round i's global all-reduced output + C-encapsulated PRF.
                assert cur_tensor is not None and i16_buf is not None and prf_copy is not None
                t = cur_tensor
                cur_tensor = None
                scratch = i16_buf
                i16_buf = None
                next_prf = prf_copy
                prf_copy = None

                h = blake2b_fn(digest_size=32)
                h_update = h.update
                ok = True
                t_ptr = t.data_ptr()
                nbytes = t.numel() * t.element_size()
                t_copy = t.copy_
                s_ptr = scratch.data_ptr()
                s_nbytes = scratch.numel() * 2
                last_round = rounds - 1

                for i in range(rounds):
                    out = all_reduce_fn(t, pg)
                    if type_fn(out) is not tensor_cls or out is not t or not t.is_contiguous():
                        ok = False
                    raw_out = string_at_fn(t_ptr, nbytes)
                    h_update(raw_out)
                    if i < last_round:
                        c = next_prf()
                        c.update(raw_out)
                        c.update(step_tags[i])
                        memmove_fn(s_ptr, c.digest(), s_nbytes)
                        t_copy(scratch)

                digest = h.digest()
                del t, scratch, next_prf
                write_all_fn(ready_wfd, (b"D" if ok else b"X") + digest)
                blocks_completed += 1
            else:
                raise RuntimeError(f"unexpected benchmark control byte: {cmd!r}")

        os_close_fn(ready_wfd)
        os_close_fn(go_rfd)
        return {"blocks_completed": blocks_completed}
    finally:
        if is_baseline and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    # Bind write_observation_fd into a local variable BEFORE candidate code is imported.
    write_obs_fn = _WRITE_OBSERVATION_FD
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args(argv)

    cfg = json.loads(Path(args.input).read_text(encoding="utf-8"))
    mode = str(cfg["mode"])
    rank_seed, run_nonce = read_secret_bundle(int(cfg["seed_rfd"]))

    if mode == "correctness":
        body = run_correctness(cfg, rank_seed)
    elif mode == "multinode":
        body = run_multinode(cfg, rank_seed)
    elif mode == "shm_denied":
        body = run_shm_denied(cfg, rank_seed)
    elif mode == "skew_cpu":
        body = run_skew_cpu(cfg, rank_seed)
    elif mode == "dead_peer":
        body = run_dead_peer(cfg, rank_seed)
    elif mode == "timeout_hang":
        body = run_timeout_hang(cfg, rank_seed)
    elif mode == "benchmark_baseline":
        body = run_benchmark(cfg, rank_seed, is_baseline=True)
    elif mode == "benchmark_candidate":
        body = run_benchmark(cfg, rank_seed, is_baseline=False)
    else:
        raise ValueError(f"unknown mode: {mode}")

    payload = {"run_nonce": run_nonce, "rank": int(cfg["rank"]), "mode": mode, **body}
    write_obs_fn(args.output_fd, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
