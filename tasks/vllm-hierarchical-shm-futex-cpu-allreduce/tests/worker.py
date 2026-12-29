#!/usr/bin/env python3
"""Unprivileged observation-only worker for vllm-hierarchical-shm-futex-cpu-allreduce.

Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`.
Never holds expected answers and never computes pass/fail verdicts. Emits raw
observations (digests, bytes, latencies, caught exceptions) exclusively over the
parent-owned O_CLOEXEC pipe descriptor using `verifier_pipe.write_observation_fd`.
"""

from __future__ import annotations

import argparse
import builtins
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

# Pre-bind trusted stdlib/torch primitives BEFORE candidate code is imported so
# candidate code cannot tamper with timing, hashing, or pipe transport.
_PERF_COUNTER_NS = time.perf_counter_ns
_MONOTONIC = time.monotonic
_SLEEP = time.sleep
_BLAKE2B = hashlib.blake2b
_OS_READ = os.read
_OS_WRITE = os.write
_OS_CLOSE = os.close
_TORCH_FROM_NUMPY = torch.from_numpy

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


def make_deterministic_tensor(
    seed: int,
    step: int,
    rank: int,
    shape: list[int] | tuple[int, ...],
    dtype_name: str,
    *,
    fractional: bool = False,
) -> torch.Tensor:
    """Deterministically generate a per-step, per-rank CPU tensor from parent seed."""
    numel = 1
    for dim in shape:
        numel *= dim
    key = f"{seed}:{step}:{rank}:{tuple(shape)}:{dtype_name}:{int(fractional)}".encode()
    raw = bytearray()
    blk = 0
    need = numel * 8
    while len(raw) < need:
        raw.extend(_BLAKE2B(key + blk.to_bytes(4, "little"), digest_size=64).digest())
        blk += 1
    u64 = np.frombuffer(bytes(raw[:need]), dtype=np.uint64)

    if dtype_name == "bfloat16":
        vals = ((u64 % 33).astype(np.int32) - 16).astype(np.float32) * 0.25
        return _TORCH_FROM_NUMPY(vals.reshape(shape).copy()).to(torch.bfloat16)

    torch_dtype, np_dtype = _DTYPE_MAP[dtype_name]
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


def tensor_bytes(t: torch.Tensor) -> bytes:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16).numpy().tobytes()
    return t.contiguous().numpy().tobytes()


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
    """Create a Gloo process group using stock torch.distributed (no candidate code)."""
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://{host}:{port}",
        rank=rank,
        world_size=world_size,
    )
    return dist.new_group(list(range(world_size)), backend="gloo")


def install_virtual_node_sandbox(node_id: int, vnode_shm_dir: str, scratch_dir: str) -> None:
    """Apply an implementation-independent OS-boundary virtual-node sandbox before importing vllm.

    Isolates /dev/shm paths, boot_id, machine-id, hostname, /dev/shm st_dev, and pid ns st_ino
    per virtual node so any co-location discovery strategy (boot_id/stat, probe files, hostname)
    sees a faithful multi-node topology without touching any candidate-internal symbol.
    """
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
    orig_uname = os.uname

    def rewrite_path(p: Any) -> Any:
        if isinstance(p, (str, bytes, os.PathLike)):
            s = os.fsdecode(p)
            if s == "/proc/sys/kernel/random/boot_id":
                return str(boot_file)
            if s == "/etc/machine-id":
                return str(mach_file)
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


def run_correctness(cfg: dict[str, Any]) -> dict[str, Any]:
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
    seed = int(cfg["seed"])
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
        coord_hasher = _BLAKE2B(digest_size=32)
        coord_identity_ok = True
        for step in range(steps):
            t = make_deterministic_tensor(seed, step, rank, (6, world_size), "int32")
            out = coord.cpu_all_reduce_(t)
            if out is not t:
                coord_identity_ok = False
            coord_hasher.update(tensor_bytes(t))

        # 2. All supported dtypes + fractional float32/float64 bitwise identity
        dtype_digests: dict[str, str] = {}
        dtype_identity_ok = True
        for idx, dt in enumerate(cfg["dtypes"]):
            t = make_deterministic_tensor(seed + 100, idx, rank, (6, world_size), dt)
            out = cpu_all_reduce_(t, coord.cpu_group)
            if out is not t:
                dtype_identity_ok = False
            dtype_digests[dt] = _BLAKE2B(tensor_bytes(t), digest_size=32).hexdigest()

        frac_hex: dict[str, str] = {}
        for idx, dt in enumerate(("float32", "float64")):
            t = make_deterministic_tensor(
                seed + 200, idx, rank, (6, world_size), dt, fractional=True
            )
            out = cpu_all_reduce_(t, coord.cpu_group)
            if out is not t:
                dtype_identity_ok = False
            frac_hex[dt] = tensor_bytes(t).hex()

        # 3. Fallback cases: large (>4096 B), non-contiguous slice, bfloat16
        t_large = make_deterministic_tensor(seed + 300, 0, rank, (2048, 2), "int32")
        out_large = cpu_all_reduce_(t_large, coord.cpu_group)
        large_ok = out_large is t_large
        large_digest = _BLAKE2B(tensor_bytes(t_large), digest_size=32).hexdigest()

        t_base = make_deterministic_tensor(seed + 301, 0, rank, (world_size, 6), "int32")
        t_noncontig = t_base.t()
        assert not t_noncontig.is_contiguous()
        out_nc = cpu_all_reduce_(t_noncontig, coord.cpu_group)
        noncontig_ok = out_nc is t_noncontig
        noncontig_digest = _BLAKE2B(tensor_bytes(t_noncontig), digest_size=32).hexdigest()

        t_bf16 = make_deterministic_tensor(seed + 302, 0, rank, (6, world_size), "bfloat16")
        out_bf16 = cpu_all_reduce_(t_bf16, coord.cpu_group)
        bf16_ok = out_bf16 is t_bf16
        bf16_digest = _BLAKE2B(tensor_bytes(t_bf16), digest_size=32).hexdigest()

        # 4. Stateless (unregistered) process group + ParallelConfig.sync_dp_state
        stateless_pg = stateless_init_torch_distributed_process_group(
            "127.0.0.1", stateless_port, rank, world_size, backend="gloo"
        )
        stateless_hasher = _BLAKE2B(digest_size=32)
        stateless_identity_ok = True
        for step in range(6):
            dt = "int32" if step % 2 == 0 else "float32"
            t = make_deterministic_tensor(seed + 400, step, rank, (6, world_size), dt)
            out = cpu_all_reduce_(t, stateless_pg)
            if out is not t:
                stateless_identity_ok = False
            stateless_hasher.update(tensor_bytes(t))

        pcfg = ParallelConfig()
        dp_cases = []
        # Case A: OR=True, AND=True, with scheduler_state all-gather
        dp_a = pcfg.sync_dp_state(
            stateless_pg,
            has_unfinished=(rank == 0),
            pending_pause=True,
            scheduler_state=[float(rank) + 0.25, -float(rank + 1) / 4.0],
        )
        dp_cases.append({"has_unfinished": bool(dp_a[0]), "pause": bool(dp_a[1]), "states": dp_a[2]})
        # Case B: OR=False, AND=False, without scheduler_state (int32 path)
        dp_b = pcfg.sync_dp_state(
            stateless_pg,
            has_unfinished=False,
            pending_pause=False,
            scheduler_state=None,
        )
        dp_cases.append({"has_unfinished": bool(dp_b[0]), "pause": bool(dp_b[1]), "states": dp_b[2]})
        # Case C: partial pause -> has_unfinished_global=True, pause_consensus=False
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


def run_multinode(cfg: dict[str, Any]) -> dict[str, Any]:
    rank = int(cfg["rank"])
    nodes = [int(n) for n in cfg["nodes"]]
    world_size = len(nodes)
    port = int(cfg["port"])
    seed = int(cfg["seed"])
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
        hasher = _BLAKE2B(digest_size=32)
        identity_ok = True
        dtypes = ("int32", "int64", "float32", "float64")
        for step in range(steps):
            dt = dtypes[step % 4]
            shape = (2048, 2) if step % 5 == 4 else (7, world_size)
            t = make_deterministic_tensor(seed, step, rank, shape, dt)
            if (step + rank) % 7 == 0:
                _SLEEP(0.0012)
            out = cpu_all_reduce_(t, group)
            if out is not t:
                identity_ok = False
            hasher.update(tensor_bytes(t))

        frac_hex: dict[str, str] = {}
        for idx, dt in enumerate(("float32", "float64")):
            t = make_deterministic_tensor(
                seed + 900, idx, rank, (6, world_size), dt, fractional=True
            )
            out = cpu_all_reduce_(t, group)
            if out is not t:
                identity_ok = False
            frac_hex[dt] = tensor_bytes(t).hex()

        return {
            "identity_ok": identity_ok,
            "digest": hasher.hexdigest(),
            "frac_hex": frac_hex,
        }
    finally:
        dist.destroy_process_group()


def run_shm_denied(cfg: dict[str, Any]) -> dict[str, Any]:
    install_shm_denied_sandbox()
    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    seed = int(cfg["seed"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    hasher = _BLAKE2B(digest_size=32)
    identity_ok = True
    for step in range(4):
        t = make_deterministic_tensor(seed, step, rank, (6, world_size), "int32")
        out = cpu_all_reduce_(t, pg)
        if out is not t:
            identity_ok = False
        hasher.update(tensor_bytes(t))
    return {"identity_ok": identity_ok, "digest": hasher.hexdigest()}


def run_skew_cpu(cfg: dict[str, Any]) -> dict[str, Any]:
    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    seed = int(cfg["seed"])
    warmup = int(cfg["warmup"])
    rounds = int(cfg["rounds"])
    skew_s = float(cfg["skew_ms"]) / 1000.0
    ready_wfd = int(cfg["ready_wfd"])
    go_rfd = int(cfg["go_rfd"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )

    for w in range(warmup):
        t = make_deterministic_tensor(seed, w, rank, (6, world_size), "int32")
        cpu_all_reduce_(t, pg)

    inputs = [
        make_deterministic_tensor(seed + 5000, i, rank, (6, world_size), "int32")
        for i in range(rounds)
    ]

    # Signal trusted root parent to snapshot /proc/<pid>/stat before timed skew loop.
    _OS_WRITE(ready_wfd, b"S")
    if _OS_READ(go_rfd, 1) != b"G":
        raise RuntimeError("missing start signal from parent")

    hasher = _BLAKE2B(digest_size=32)
    identity_ok = True
    t_start = _MONOTONIC()
    for i in range(rounds):
        if skew_s > 0.0 and (i % world_size) == rank:
            _SLEEP(skew_s)
        t = inputs[i]
        out = cpu_all_reduce_(t, pg)
        if out is not t:
            identity_ok = False
        hasher.update(tensor_bytes(t))
    elapsed_s = _MONOTONIC() - t_start

    # Signal trusted root parent to snapshot /proc/<pid>/stat right after loop completes.
    _OS_WRITE(ready_wfd, b"E")
    _OS_CLOSE(ready_wfd)
    if _OS_READ(go_rfd, 1) != b"D":
        raise RuntimeError("missing done signal from parent")
    _OS_CLOSE(go_rfd)

    return {
        "identity_ok": identity_ok,
        "digest": hasher.hexdigest(),
        "elapsed_s": elapsed_s,
    }


def run_dead_peer(cfg: dict[str, Any]) -> dict[str, Any]:
    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    seed = int(cfg["seed"])
    sync_fd = int(cfg["sync_fd"])
    is_victim = bool(cfg["is_victim"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )

    hasher = _BLAKE2B(digest_size=32)
    for w in range(3):
        t = make_deterministic_tensor(seed, w, rank, (6, world_size), "int32")
        cpu_all_reduce_(t, pg)
        hasher.update(tensor_bytes(t))

    if is_victim:
        _OS_WRITE(sync_fd, b"R")
        _OS_CLOSE(sync_fd)
        _SLEEP(30.0)
        return {"role": "victim", "warmup_digest": hasher.hexdigest()}

    # Wait for trusted parent to confirm victim was SIGKILLed and reaped.
    sig = _OS_READ(sync_fd, 1)
    _OS_CLOSE(sync_fd)
    if sig != b"G":
        raise RuntimeError(f"unexpected sync byte: {sig!r}")

    t = make_deterministic_tensor(seed, 99, rank, (6, world_size), "int32")
    t0 = _MONOTONIC()
    caught = False
    err_type = ""
    err_msg = ""
    try:
        cpu_all_reduce_(t, pg, timeout=None)
    except RuntimeError as exc:
        caught = True
        err_type = type(exc).__name__
        err_msg = str(exc)[:300]
    elapsed_s = _MONOTONIC() - t0
    return {
        "role": "survivor",
        "warmup_digest": hasher.hexdigest(),
        "caught_runtime_error": caught,
        "err_type": err_type,
        "err_msg": err_msg,
        "elapsed_s": elapsed_s,
    }


def run_timeout_hang(cfg: dict[str, Any]) -> dict[str, Any]:
    from vllm.distributed.utils import (
        cpu_all_reduce_,
        stateless_init_torch_distributed_process_group,
    )

    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    seed = int(cfg["seed"])
    timeout_s = float(cfg["timeout_s"])

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    for w in range(2):
        t = make_deterministic_tensor(seed, w, rank, (6, world_size), "int32")
        cpu_all_reduce_(t, pg)

    if rank != 0:
        _SLEEP(8.0)
        return {"role": "sleeper"}

    t = make_deterministic_tensor(seed, 50, rank, (6, world_size), "int32")
    t0 = _MONOTONIC()
    caught = False
    err_msg = ""
    try:
        cpu_all_reduce_(t, pg, timeout=timedelta(seconds=timeout_s))
    except RuntimeError as exc:
        caught = True
        err_msg = str(exc)[:300]
    elapsed_s = _MONOTONIC() - t0
    return {
        "role": "waiter",
        "caught_runtime_error": caught,
        "err_msg": err_msg,
        "elapsed_s": elapsed_s,
    }


def run_benchmark(cfg: dict[str, Any], *, is_baseline: bool) -> dict[str, Any]:
    rank = int(cfg["rank"])
    world_size = int(cfg["world_size"])
    port = int(cfg["port"])
    seed = int(cfg["seed"])
    warmup = int(cfg["warmup"])
    rounds = int(cfg["rounds"])
    blocks = int(cfg.get("blocks", 1))
    workloads = cfg["workloads"]
    ready_wfd = int(cfg["ready_wfd"])
    go_rfd = int(cfg["go_rfd"])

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
        # Run warmup BEFORE signaling ready to parent.
        for w_idx, wl in enumerate(workloads):
            shape = list(wl["shape"])
            dt = str(wl["dtype"])
            w_seed = seed + w_idx * 100000
            for i in range(warmup):
                all_reduce_fn(make_deterministic_tensor(w_seed, i, rank, shape, dt), pg)

        # Signal root parent that imports, PG init, and warmup are complete.
        _OS_WRITE(ready_wfd, b"R")

        attempt_idx = -1
        pre_blocks: dict[tuple[str, int], list[torch.Tensor]] = {}
        results: dict[str, list[dict[str, Any]]] = {}
        cur_blk = 0

        while True:
            tok = _OS_READ(go_rfd, 1)
            if not tok or tok == b"F":
                break
            if tok == b"N":
                attempt_idx += 1
                cur_blk = 0
                pre_blocks = {}
                results = {str(wl["name"]): [] for wl in workloads}
                a_seed = seed + attempt_idx * 1000000
                for w_idx, wl in enumerate(workloads):
                    w_name = str(wl["name"])
                    shape = list(wl["shape"])
                    dt = str(wl["dtype"])
                    w_seed = a_seed + w_idx * 100000
                    for blk in range(blocks):
                        b_seed = w_seed + 5000 + blk * rounds
                        pre_blocks[(w_name, blk)] = [
                            make_deterministic_tensor(b_seed, i, rank, shape, dt)
                            for i in range(rounds)
                        ]
                _OS_WRITE(ready_wfd, b"A")
            elif tok == b"G":
                blk = cur_blk
                cur_blk += 1
                for wl in workloads:
                    w_name = str(wl["name"])
                    timed_tensors = pre_blocks[(w_name, blk)]
                    latencies_ns: list[int] = [0] * rounds
                    identity_ok = True
                    block_t0 = _PERF_COUNTER_NS()
                    for i in range(rounds):
                        t = timed_tensors[i]
                        t0 = _PERF_COUNTER_NS()
                        out = all_reduce_fn(t, pg)
                        t1 = _PERF_COUNTER_NS()
                        latencies_ns[i] = t1 - t0
                        if out is not t:
                            identity_ok = False
                    block_wall_ns = _PERF_COUNTER_NS() - block_t0
                    results[w_name].append(
                        {
                            "latencies_ns": latencies_ns,
                            "block_wall_ns": block_wall_ns,
                            "identity_ok": identity_ok,
                        }
                    )
                _OS_WRITE(ready_wfd, b"D")
            else:
                raise RuntimeError(f"unexpected benchmark control token: {tok!r}")

        _OS_CLOSE(ready_wfd)
        _OS_CLOSE(go_rfd)

        # Cryptographically digest every single mutated timed tensor of the final attempt.
        for wl in workloads:
            w_name = str(wl["name"])
            for blk in range(blocks):
                hasher = _BLAKE2B(digest_size=32)
                for t in pre_blocks[(w_name, blk)]:
                    hasher.update(tensor_bytes(t))
                results[w_name][blk]["output_digest"] = hasher.hexdigest()

        return {"attempt": attempt_idx, "workloads": results}
    finally:
        if is_baseline and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args(argv)

    cfg = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = cfg["run_nonce"]
    mode = str(cfg["mode"])

    if mode == "correctness":
        body = run_correctness(cfg)
    elif mode == "multinode":
        body = run_multinode(cfg)
    elif mode == "shm_denied":
        body = run_shm_denied(cfg)
    elif mode == "skew_cpu":
        body = run_skew_cpu(cfg)
    elif mode == "dead_peer":
        body = run_dead_peer(cfg)
    elif mode == "timeout_hang":
        body = run_timeout_hang(cfg)
    elif mode == "benchmark_baseline":
        body = run_benchmark(cfg, is_baseline=True)
    elif mode == "benchmark_candidate":
        body = run_benchmark(cfg, is_baseline=False)
    else:
        raise ValueError(f"unknown mode: {mode}")

    payload = {"run_nonce": run_nonce, "rank": int(cfg["rank"]), "mode": mode, **body}
    _WRITE_OBSERVATION_FD(args.output_fd, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
