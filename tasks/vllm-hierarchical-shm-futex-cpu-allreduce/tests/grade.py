#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-hierarchical-shm-futex-cpu-allreduce.

Never imports candidate vLLM code. Safely snapshots /workspace/vllm/vllm into a
root-owned read-only tree (`copy_tree_nofollow(..., strict=True)`), spawns real
multi-process unprivileged ranks (`uid=65534`, `setpriv --no-new-privs`,
`env -i`, `python3 -I`) with per-rank `O_CLOEXEC` result pipes (`verifier_pipe.py`),
independently computes all reference reduction outputs and cryptographic digests,
enforces kernel-measured CPU burn, SIGKILL dead-peer fail-fast, `/dev/shm` hygiene,
and pre/post CPU baseline hardware stability (`<= 5%` drift), and publishes an
atomic Mode A continuous `[0.0, 1.0]` roofline reward + rubric breakdown.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib
import verifier_pipe

UNPRIV_UID = 65534
UNPRIV_GID = 65534
MAX_OBS_BYTES = 16 * 1024 * 1024
MAX_STREAM_BYTES = 512 * 1024

# Continuous roofline parameters (calibrated via real Harbor --ci-parity runs).
# Weighted geometric speedup S = (speedup_p50 ** 0.75) * (speedup_p99 ** 0.25) on 3-rank DP sync.
ROOFLINE_SPEEDUP_FLOOR = 1.35
ROOFLINE_SPEEDUP_CEIL = 11.8
HW_PROBE_MAX_DRIFT = 0.05
SKEW_CPU_BURN_MAX_RATIO = 0.15

_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, input_path, output_fd = sys.argv[1:5]
if snapshot_dir:
    sys.path.append(snapshot_dir)
sys.argv = [worker_script, "--input", input_path, "--output-fd", output_fd]
runpy.run_path(worker_script, run_name="__main__")
""".strip()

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


def alloc_free_ports(count: int) -> list[int]:
    ports: list[int] = []
    socks: list[socket.socket] = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            ports.append(int(s.getsockname()[1]))
            socks.append(s)
    finally:
        for s in socks:
            s.close()
    return ports


def make_deterministic_tensor(
    seed: int,
    step: int,
    rank: int,
    shape: list[int] | tuple[int, ...],
    dtype_name: str,
    *,
    fractional: bool = False,
) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    key = f"{seed}:{step}:{rank}:{tuple(shape)}:{dtype_name}:{int(fractional)}".encode()
    raw = bytearray()
    blk = 0
    need = numel * 8
    while len(raw) < need:
        raw.extend(hashlib.blake2b(key + blk.to_bytes(4, "little"), digest_size=64).digest())
        blk += 1
    u64 = np.frombuffer(bytes(raw[:need]), dtype=np.uint64)

    if dtype_name == "bfloat16":
        vals = ((u64 % 33).astype(np.int32) - 16).astype(np.float32) * 0.25
        return torch.from_numpy(vals.reshape(shape).copy()).to(torch.bfloat16)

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
    return torch.from_numpy(arr.reshape(shape).copy()).to(torch_dtype)


def tensor_bytes(t: torch.Tensor) -> bytes:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16).numpy().tobytes()
    return t.contiguous().numpy().tobytes()


def expected_sum_tensor(
    seed: int,
    step: int,
    world_size: int,
    shape: list[int] | tuple[int, ...],
    dtype_name: str,
    *,
    fractional: bool = False,
    noncontig: bool = False,
) -> torch.Tensor:
    total = None
    for r in range(world_size):
        if noncontig:
            base = make_deterministic_tensor(seed, step, r, (shape[1], shape[0]), dtype_name)
            t = base.t().contiguous().clone()
        else:
            t = make_deterministic_tensor(seed, step, r, shape, dtype_name, fractional=fractional)
        if total is None:
            total = t.clone()
        else:
            total.add_(t)
    assert total is not None
    return total


def expected_digest_over_steps(
    seed: int,
    steps: int,
    world_size: int,
    shape_fn: Any,
    dtype_fn: Any,
) -> str:
    hasher = hashlib.blake2b(digest_size=32)
    for step in range(steps):
        t = expected_sum_tensor(seed, step, world_size, shape_fn(step), dtype_fn(step))
        hasher.update(tensor_bytes(t))
    return hasher.hexdigest()


def run_cpu_baseline_probe(trials: int = 15) -> float:
    """Deterministic L1-resident single-thread CPU baseline hardware probe in the trusted root parent."""
    h = hashlib.sha256
    buf = b"vllm-shm-futex-hw-probe-20261217-vllm-shm-futex-hw-probe-2026121"
    # Warm up CPU frequency governor before taking samples.
    for _ in range(15000):
        h(buf).digest()
    samples: list[float] = []
    for _ in range(trials):
        c0 = time.process_time()
        for _ in range(60000):
            h(buf).digest()
        samples.append(time.process_time() - c0)
    # Minimum across 15 L1-resident ~18ms CPU-time samples isolates sustained throttling/contention drift.
    return min(samples)


def read_proc_cpu_ticks(pid: int) -> int:
    """Read kernel (utime + stime) clock ticks from /proc/<pid>/stat."""
    raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    rparen = raw.rfind(")")
    if rparen == -1:
        return 0
    fields = raw[rparen + 2 :].split()
    # After '(comm) ', utime is field 14 (index 11) and stime is field 15 (index 12).
    return int(fields[11]) + int(fields[12])


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def kill_pgrp(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def reap_with_rusage(pid: int, timeout_s: float = 5.0) -> tuple[int, float]:
    """Reap child pid via os.wait4 and return (exit_code, cpu_seconds)."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            wpid, status, rusage = os.wait4(pid, os.WNOHANG)
        except ChildProcessError:
            return -1, 0.0
        if wpid == pid:
            cpu_s = float(rusage.ru_utime) + float(rusage.ru_stime)
            if os.WIFEXITED(status):
                return os.WEXITSTATUS(status), cpu_s
            if os.WIFSIGNALED(status):
                return -os.WTERMSIG(status), cpu_s
            return -1, cpu_s
        if time.monotonic() >= deadline:
            kill_pgrp(pid)
            try:
                _, status, rusage = os.wait4(pid, 0)
                cpu_s = float(rusage.ru_utime) + float(rusage.ru_stime)
                return -9, cpu_s
            except ChildProcessError:
                return -9, 0.0
        time.sleep(0.01)


def launch_rank_group(
    *,
    worker_script: Path,
    snapshot_dir: Path | None,
    rank_payloads: list[dict[str, Any]],
    timeout_sec: float = 60.0,
    extra_pass_fds: list[tuple[int, ...]] | None = None,
    on_started: Any = None,
) -> list[dict[str, Any]]:
    """Spawn N unprivileged rank processes with O_CLOEXEC observation pipes and os.wait4 rusage."""
    world_size = len(rank_payloads)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="vllm-ar-ranks-")
    staging = Path(tmp_ctx.name)
    os.chmod(staging, 0o755)

    setpriv_bin = shutil.which("setpriv")
    if setpriv_bin is None:
        raise RuntimeError("setpriv is required for unprivileged rank isolation")

    procs: list[subprocess.Popen[bytes]] = []
    obs_rfds: list[int] = []
    run_nonces: list[str] = []
    obs_chunks: list[list[bytes]] = [[] for _ in range(world_size)]
    obs_sizes: list[int] = [0] * world_size
    stderr_chunks: list[list[bytes]] = [[] for _ in range(world_size)]
    stderr_sizes: list[int] = [0] * world_size
    stdout_chunks: list[list[bytes]] = [[] for _ in range(world_size)]
    stdout_sizes: list[int] = [0] * world_size

    wall_t0 = time.perf_counter()
    try:
        for r in range(world_size):
            r_dir = staging / f"r{r}"
            in_dir = r_dir / "in"
            scratch = r_dir / "scratch"
            in_dir.mkdir(parents=True)
            scratch.mkdir(parents=True)
            os.chmod(r_dir, 0o755)
            os.chown(scratch, UNPRIV_UID, UNPRIV_GID)
            os.chmod(scratch, 0o700)

            nonce = secrets.token_hex(16)
            run_nonces.append(nonce)
            payload = {
                "run_nonce": nonce,
                "rank": r,
                "world_size": world_size,
                "scratch_dir": str(scratch),
                **rank_payloads[r],
            }
            in_path = in_dir / "input.json"
            in_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.chmod(in_path, 0o444)
            os.chmod(in_dir, 0o555)

            rfd, wfd = verifier_pipe.create_cloexec_pipe()
            os.set_blocking(rfd, False)
            obs_rfds.append(rfd)

            pass_fds = [wfd]
            if extra_pass_fds is not None and extra_pass_fds[r]:
                pass_fds.extend(extra_pass_fds[r])

            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch),
                "TMPDIR": str(scratch),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "VLLM_TARGET_DEVICE": "cpu",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TORCH_NUM_THREADS": "1",
                "VERIFIER_OUTPUT_FD": str(wfd),
            }
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
            snap_arg = str(snapshot_dir) if snapshot_dir is not None else ""
            cmd = [
                setpriv_bin,
                f"--reuid={UNPRIV_UID}",
                f"--regid={UNPRIV_GID}",
                "--clear-groups",
                "--no-new-privs",
                "env",
                "-i",
                *env_pairs,
                sys.executable,
                "-I",
                "-c",
                _WORKER_BOOTSTRAP,
                str(worker_script),
                snap_arg,
                str(in_path),
                str(wfd),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(scratch),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=tuple(pass_fds),
                start_new_session=True,
            )
            os.close(wfd)
            procs.append(proc)

        if on_started is not None:
            on_started(procs)

        sel = selectors.DefaultSelector()
        try:
            for r, proc in enumerate(procs):
                sel.register(obs_rfds[r], selectors.EVENT_READ, data=("obs", r))
                assert proc.stdout is not None and proc.stderr is not None
                out_fd = proc.stdout.fileno()
                err_fd = proc.stderr.fileno()
                os.set_blocking(out_fd, False)
                os.set_blocking(err_fd, False)
                sel.register(out_fd, selectors.EVENT_READ, data=("stdout", r))
                sel.register(err_fd, selectors.EVENT_READ, data=("stderr", r))

            deadline = time.monotonic() + timeout_sec
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for proc in procs:
                        kill_pgrp(proc.pid)
                    raise TimeoutError(f"rank group timed out after {timeout_sec}s")
                events = sel.select(timeout=min(remaining, 0.2))
                for key, _ in events:
                    tag, r = key.data
                    fd = key.fileobj
                    assert isinstance(fd, int)
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EINTR):
                            continue
                        chunk = b""
                    if not chunk:
                        sel.unregister(fd)
                        continue
                    if tag == "obs":
                        obs_sizes[r] += len(chunk)
                        if obs_sizes[r] > MAX_OBS_BYTES:
                            for proc in procs:
                                kill_pgrp(proc.pid)
                            raise RuntimeError(f"rank {r} exceeded MAX_OBS_BYTES")
                        obs_chunks[r].append(chunk)
                    elif tag == "stdout":
                        if stdout_sizes[r] < MAX_STREAM_BYTES:
                            keep = chunk[: MAX_STREAM_BYTES - stdout_sizes[r]]
                            stdout_chunks[r].append(keep)
                            stdout_sizes[r] += len(keep)
                    elif tag == "stderr":
                        if stderr_sizes[r] < MAX_STREAM_BYTES:
                            keep = chunk[: MAX_STREAM_BYTES - stderr_sizes[r]]
                            stderr_chunks[r].append(keep)
                            stderr_sizes[r] += len(keep)
        finally:
            sel.close()
            for rfd in obs_rfds:
                try:
                    os.close(rfd)
                except OSError:
                    pass
            for proc in procs:
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

        wall_s = time.perf_counter() - wall_t0
        results: list[dict[str, Any]] = []
        for r, proc in enumerate(procs):
            rc, cpu_s = reap_with_rusage(proc.pid)
            raw = b"".join(obs_chunks[r])
            stderr_txt = b"".join(stderr_chunks[r]).decode("utf-8", errors="replace")
            stdout_txt = b"".join(stdout_chunks[r]).decode("utf-8", errors="replace")
            obs_obj: dict[str, Any] | None = None
            if raw:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict) and parsed.get("run_nonce") == run_nonces[r]:
                    obs_obj = parsed
            results.append(
                {
                    "rank": r,
                    "returncode": rc,
                    "cpu_s": cpu_s,
                    "wall_s": wall_s,
                    "obs": obs_obj,
                    "stderr": stderr_txt[-1200:],
                    "stdout": stdout_txt[-600:],
                }
            )
        return results
    finally:
        for proc in procs:
            kill_pgrp(proc.pid)
            try:
                os.wait4(proc.pid, os.WNOHANG)
            except ChildProcessError:
                pass
        verifier_lib.terminate_agent_processes(UNPRIV_UID, max_rounds=40)
        tmp_ctx.cleanup()


def check_correctness_world(
    worker_script: Path, snapshot_dir: Path, world_size: int
) -> dict[str, Any]:
    port, stateless_port = alloc_free_ports(2)
    seed = secrets.randbits(31)
    steps = 12
    dtypes = ["int8", "uint8", "int16", "int32", "int64", "float16", "float32", "float64"]
    payloads = [
        {
            "mode": "correctness",
            "port": port,
            "stateless_port": stateless_port,
            "seed": seed,
            "steps": steps,
            "dtypes": dtypes,
        }
        for _ in range(world_size)
    ]
    try:
        ranks = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads,
            timeout_sec=180.0,
        )
    except Exception as exc:
        return {"passed": False, "world_size": world_size, "errors": [f"launch failed: {exc}"]}

    errors: list[str] = []
    for res in ranks:
        if res["returncode"] != 0 or res["obs"] is None:
            errors.append(f"rank {res['rank']} failed rc={res['returncode']} stderr={res['stderr'][-300:]!r}")
    if errors:
        return {"passed": False, "world_size": world_size, "errors": errors}

    # Compute exact reference digests in trusted root parent.
    exp_coord = expected_digest_over_steps(
        seed, steps, world_size, lambda _: (6, world_size), lambda _: "int32"
    )
    exp_dtypes = {
        dt: hashlib.blake2b(
            tensor_bytes(expected_sum_tensor(seed + 100, idx, world_size, (6, world_size), dt)),
            digest_size=32,
        ).hexdigest()
        for idx, dt in enumerate(dtypes)
    }
    exp_large = hashlib.blake2b(
        tensor_bytes(expected_sum_tensor(seed + 300, 0, world_size, (2048, 2), "int32")),
        digest_size=32,
    ).hexdigest()
    exp_noncontig = hashlib.blake2b(
        tensor_bytes(
            expected_sum_tensor(seed + 301, 0, world_size, (6, world_size), "int32", noncontig=True)
        ),
        digest_size=32,
    ).hexdigest()
    exp_bf16 = hashlib.blake2b(
        tensor_bytes(expected_sum_tensor(seed + 302, 0, world_size, (6, world_size), "bfloat16")),
        digest_size=32,
    ).hexdigest()
    exp_stateless = expected_digest_over_steps(
        seed + 400,
        6,
        world_size,
        lambda _: (6, world_size),
        lambda s: "int32" if s % 2 == 0 else "float32",
    )
    exp_frac = {
        dt: expected_sum_tensor(seed + 200, idx, world_size, (6, world_size), dt, fractional=True)
        for idx, dt in enumerate(("float32", "float64"))
    }
    exp_dp_a_states = [[float(r) + 0.25, -float(r + 1) / 4.0] for r in range(world_size)]
    exp_dp_c_states = [[float(r) * 1.5, 0.5] for r in range(world_size)]

    ref_frac_hex: dict[str, str] = {}
    for res in ranks:
        r = res["rank"]
        obs = res["obs"]
        assert obs is not None
        if not obs.get("coord_identity_ok") or obs.get("coord_digest") != exp_coord:
            errors.append(f"rank {r}: coord cpu_all_reduce_ mismatch")
        if not obs.get("dtype_identity_ok") or obs.get("dtype_digests") != exp_dtypes:
            errors.append(f"rank {r}: dtype mismatch")
        if not obs.get("large_ok") or obs.get("large_digest") != exp_large:
            errors.append(f"rank {r}: large tensor fallback mismatch")
        if not obs.get("noncontig_ok") or obs.get("noncontig_digest") != exp_noncontig:
            errors.append(f"rank {r}: non-contiguous fallback mismatch")
        if not obs.get("bf16_ok") or obs.get("bf16_digest") != exp_bf16:
            errors.append(f"rank {r}: bfloat16 fallback mismatch")
        if not obs.get("stateless_identity_ok") or obs.get("stateless_digest") != exp_stateless:
            errors.append(f"rank {r}: stateless PG mismatch")

        # Bitwise identity across ranks + numerical accuracy vs float64 reference on fractional floats
        for dt, atol in (("float32", 1e-4), ("float64", 1e-11)):
            hex_bytes = obs["frac_hex"][dt]
            if dt not in ref_frac_hex:
                ref_frac_hex[dt] = hex_bytes
                np_dt = np.float32 if dt == "float32" else np.float64
                arr = np.frombuffer(bytes.fromhex(hex_bytes), dtype=np_dt).reshape(6, world_size)
                if not np.allclose(arr, exp_frac[dt].numpy(), rtol=1e-5, atol=atol):
                    errors.append(f"rank {r}: fractional {dt} value mismatch")
            elif hex_bytes != ref_frac_hex[dt]:
                errors.append(f"rank {r}: fractional {dt} not bitwise identical across ranks")

        # ParallelConfig.sync_dp_state checks (OR, AND, all-gather)
        dp_cases = obs.get("dp_cases", [])
        if len(dp_cases) != 3:
            errors.append(f"rank {r}: missing sync_dp_state results")
        else:
            if dp_cases[0] != {"has_unfinished": True, "pause": True, "states": exp_dp_a_states}:
                errors.append(f"rank {r}: sync_dp_state case A mismatch")
            if dp_cases[1] != {"has_unfinished": False, "pause": False, "states": None}:
                errors.append(f"rank {r}: sync_dp_state case B mismatch")
            if dp_cases[2] != {"has_unfinished": True, "pause": False, "states": exp_dp_c_states}:
                errors.append(f"rank {r}: sync_dp_state case C mismatch")

    return {"passed": not errors, "world_size": world_size, "errors": errors[:10]}


def check_multinode_topology(
    worker_script: Path, snapshot_dir: Path, nodes: list[int]
) -> dict[str, Any]:
    world_size = len(nodes)
    (port,) = alloc_free_ports(1)
    seed = secrets.randbits(31)
    steps = 20
    run_tag = f"vllm_vnode_{secrets.token_hex(6)}"
    vnode_dirs: dict[int, Path] = {}
    errors: list[str] = []

    try:
        for nid in sorted(set(nodes)):
            d = Path("/dev/shm") / f"{run_tag}_n{nid}"
            d.mkdir(mode=0o700, exist_ok=False)
            os.chown(d, UNPRIV_UID, UNPRIV_GID)
            vnode_dirs[nid] = d

        payloads = [
            {
                "mode": "multinode",
                "port": port,
                "nodes": nodes,
                "seed": seed,
                "steps": steps,
                "vnode_shm_dir": str(vnode_dirs[nodes[r]]),
            }
            for r in range(world_size)
        ]
        try:
            ranks = launch_rank_group(
                worker_script=worker_script,
                snapshot_dir=snapshot_dir,
                rank_payloads=payloads,
                timeout_sec=120.0,
            )
        except Exception as exc:
            errors.append(f"multinode launch failed: {exc}")
            ranks = []

        for res in ranks:
            if res["returncode"] != 0 or res["obs"] is None:
                errors.append(
                    f"rank {res['rank']} failed rc={res['returncode']} stderr={res['stderr'][-300:]!r}"
                )
        if not errors:
            dtypes = ("int32", "int64", "float32", "float64")
            exp_digest = expected_digest_over_steps(
                seed,
                steps,
                world_size,
                lambda s: (2048, 2) if s % 5 == 4 else (7, world_size),
                lambda s: dtypes[s % 4],
            )
            exp_frac = {
                dt: expected_sum_tensor(seed + 900, idx, world_size, (6, world_size), dt, fractional=True)
                for idx, dt in enumerate(("float32", "float64"))
            }
            ref_frac: dict[str, str] = {}
            for res in ranks:
                r = res["rank"]
                obs = res["obs"]
                assert obs is not None
                if not obs.get("identity_ok") or obs.get("digest") != exp_digest:
                    errors.append(f"rank {r}: multinode {nodes} digest mismatch")
                for dt, atol in (("float32", 1e-4), ("float64", 1e-11)):
                    hb = obs["frac_hex"][dt]
                    if dt not in ref_frac:
                        ref_frac[dt] = hb
                        np_dt = np.float32 if dt == "float32" else np.float64
                        arr = np.frombuffer(bytes.fromhex(hb), dtype=np_dt).reshape(6, world_size)
                        if not np.allclose(arr, exp_frac[dt].numpy(), rtol=1e-5, atol=atol):
                            errors.append(f"rank {r}: multinode fractional {dt} value mismatch")
                    elif hb != ref_frac[dt]:
                        errors.append(f"rank {r}: multinode fractional {dt} not bitwise identical")

        # Verify zero leaked files inside per-vnode /dev/shm directories
        for nid, d in vnode_dirs.items():
            leftovers = list(d.iterdir())
            if leftovers:
                errors.append(f"vnode {nid} leaked shm entries: {[p.name for p in leftovers]}")
    finally:
        for d in vnode_dirs.values():
            shutil.rmtree(d, ignore_errors=True)

    return {"passed": not errors, "nodes": nodes, "errors": errors[:10]}


def check_shm_denied_fallback(worker_script: Path, snapshot_dir: Path) -> dict[str, Any]:
    (port,) = alloc_free_ports(1)
    seed = secrets.randbits(31)
    world_size = 2
    payloads = [
        {"mode": "shm_denied", "port": port, "seed": seed}
        for _ in range(world_size)
    ]
    ranks = launch_rank_group(
        worker_script=worker_script,
        snapshot_dir=snapshot_dir,
        rank_payloads=payloads,
        timeout_sec=45.0,
    )
    exp_digest = expected_digest_over_steps(
        seed, 4, world_size, lambda _: (6, world_size), lambda _: "int32"
    )
    errors: list[str] = []
    for res in ranks:
        if res["returncode"] != 0 or res["obs"] is None:
            errors.append(f"rank {res['rank']} failed rc={res['returncode']}")
        elif not res["obs"].get("identity_ok") or res["obs"].get("digest") != exp_digest:
            errors.append(f"rank {res['rank']} shm_denied digest mismatch")
    return {"passed": not errors, "errors": errors[:5]}


def check_skew_cpu_burn(worker_script: Path, snapshot_dir: Path) -> dict[str, Any]:
    """Measure kernel /proc/<pid>/stat CPU ticks strictly across the skewed collective loop."""
    world_size = 4
    warmup = 15
    rounds = 40
    skew_ms = 10.0
    clk_tck = float(os.sysconf("SC_CLK_TCK"))

    (port,) = alloc_free_ports(1)
    seed = secrets.randbits(31)
    ready_pipes = [verifier_pipe.create_cloexec_pipe() for _ in range(world_size)]
    go_pipes = [verifier_pipe.create_cloexec_pipe() for _ in range(world_size)]
    loop_ticks: dict[str, list[int]] = {"start": [], "end": []}
    errors: list[str] = []

    try:
        payloads = [
            {
                "mode": "skew_cpu",
                "port": port,
                "seed": seed,
                "warmup": warmup,
                "rounds": rounds,
                "skew_ms": skew_ms,
                "ready_wfd": ready_pipes[r][1],
                "go_rfd": go_pipes[r][0],
            }
            for r in range(world_size)
        ]
        extra_fds = [(ready_pipes[r][1], go_pipes[r][0]) for r in range(world_size)]

        def wait_all_bytes(expected: bytes, timeout_s: float) -> None:
            pending = {ready_pipes[r][0]: r for r in range(world_size)}
            sel = selectors.DefaultSelector()
            try:
                for fd in pending:
                    sel.register(fd, selectors.EVENT_READ)
                deadline = time.monotonic() + timeout_s
                while pending:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"skew_cpu barrier timed out waiting for {expected!r}")
                    for key, _ in sel.select(timeout=min(rem, 0.2)):
                        fd = key.fileobj
                        assert isinstance(fd, int)
                        b = os.read(fd, 1)
                        if b != expected:
                            raise RuntimeError(f"skew_cpu barrier expected {expected!r}, got {b!r}")
                        sel.unregister(fd)
                        del pending[fd]
            finally:
                sel.close()

        def orchestrate_skew(procs: list[subprocess.Popen[bytes]]) -> None:
            for r in range(world_size):
                os.close(ready_pipes[r][1])
                os.close(go_pipes[r][0])
            # Wait for all ranks to finish imports + warmup, then snapshot /proc/<pid>/stat.
            wait_all_bytes(b"S", timeout_s=25.0)
            loop_ticks["start"] = [read_proc_cpu_ticks(p.pid) for p in procs]
            for r in range(world_size):
                os.write(go_pipes[r][1], b"G")
            # Wait for all ranks to finish the 40 skewed rounds, then snapshot /proc/<pid>/stat.
            wait_all_bytes(b"E", timeout_s=25.0)
            loop_ticks["end"] = [read_proc_cpu_ticks(p.pid) for p in procs]
            for r in range(world_size):
                os.write(go_pipes[r][1], b"D")
                os.close(go_pipes[r][1])
                os.close(ready_pipes[r][0])

        ranks = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads,
            timeout_sec=60.0,
            extra_pass_fds=extra_fds,
            on_started=orchestrate_skew,
        )
        exp_digest = expected_digest_over_steps(
            seed + 5000, rounds, world_size, lambda _: (6, world_size), lambda _: "int32"
        )
        for res in ranks:
            if res["returncode"] != 0 or res["obs"] is None:
                errors.append(f"skew rank {res['rank']} failed rc={res['returncode']}")
            elif not res["obs"].get("identity_ok") or res["obs"].get("digest") != exp_digest:
                errors.append(f"skew rank {res['rank']} digest mismatch")
        if errors or len(loop_ticks["start"]) != world_size or len(loop_ticks["end"]) != world_size:
            return {"passed": False, "errors": errors or ["missing proc stat snapshots"]}

        per_rank_cpu_s = [
            max(0, loop_ticks["end"][r] - loop_ticks["start"][r]) / clk_tck
            for r in range(world_size)
        ]
        loop_cpu_s = sum(per_rank_cpu_s)
        total_wait_s = rounds * (world_size - 1) * (skew_ms / 1000.0)
        burn_ratio = loop_cpu_s / total_wait_s
        passed = burn_ratio <= SKEW_CPU_BURN_MAX_RATIO
        if not passed:
            errors.append(
                f"skewed CPU burn ratio {burn_ratio:.3f} exceeds max {SKEW_CPU_BURN_MAX_RATIO:.2f} "
                f"(loop_cpu_s={loop_cpu_s:.4f}, total_wait_s={total_wait_s:.4f})"
            )
        return {
            "passed": passed,
            "loop_cpu_s": round(loop_cpu_s, 4),
            "per_rank_cpu_s": [round(x, 4) for x in per_rank_cpu_s],
            "total_wait_s": round(total_wait_s, 4),
            "cpu_burn_ratio": round(burn_ratio, 4),
            "errors": errors,
        }
    except Exception as exc:
        return {"passed": False, "errors": [f"skew_cpu exception: {exc}"]}
    finally:
        for fd in (*(x for pair in ready_pipes for x in pair), *(x for pair in go_pipes for x in pair)):
            try:
                os.close(fd)
            except OSError:
                pass


def check_dead_peer_and_timeout(worker_script: Path, snapshot_dir: Path) -> dict[str, Any]:
    errors: list[str] = []

    # Sub-check A: Trusted parent SIGKILLs rank 3 mid-collective; surviving ranks 0..2 must fail fast with timeout=None.
    world_size = 4
    (port_a,) = alloc_free_ports(1)
    seed_a = secrets.randbits(31)
    ready_rfd, ready_wfd = verifier_pipe.create_cloexec_pipe()
    go_pipes = [verifier_pipe.create_cloexec_pipe() for _ in range(world_size - 1)]
    parent_kill_elapsed_s: dict[str, float] = {}

    try:
        payloads_a = []
        extra_fds: list[tuple[int, ...]] = []
        for r in range(world_size):
            if r == world_size - 1:
                payloads_a.append(
                    {
                        "mode": "dead_peer",
                        "port": port_a,
                        "seed": seed_a,
                        "sync_fd": ready_wfd,
                        "is_victim": True,
                    }
                )
                extra_fds.append((ready_wfd,))
            else:
                go_rfd = go_pipes[r][0]
                payloads_a.append(
                    {
                        "mode": "dead_peer",
                        "port": port_a,
                        "seed": seed_a,
                        "sync_fd": go_rfd,
                        "is_victim": False,
                    }
                )
                extra_fds.append((go_rfd,))

        def orchestrate_sigkill(procs: list[subprocess.Popen[bytes]]) -> None:
            # Close child ends in parent right after spawn.
            os.close(ready_wfd)
            for go_rfd, _ in go_pipes:
                os.close(go_rfd)
            # Wait up to 15s for victim rank to finish warmup and write b"R".
            sel = selectors.DefaultSelector()
            try:
                sel.register(ready_rfd, selectors.EVENT_READ)
                ev = sel.select(timeout=15.0)
                if not ev:
                    for p in procs:
                        kill_pgrp(p.pid)
                    raise TimeoutError("victim rank never signaled ready")
                b = os.read(ready_rfd, 1)
                if b != b"R":
                    raise RuntimeError(f"unexpected ready byte: {b!r}")
            finally:
                sel.close()
                os.close(ready_rfd)

            # SIGKILL victim rank and reap it before releasing survivors.
            victim_pid = procs[world_size - 1].pid
            os.kill(victim_pid, signal.SIGKILL)
            reap_with_rusage(victim_pid, timeout_s=5.0)
            parent_kill_elapsed_s["t0"] = time.monotonic()
            for _, go_wfd in go_pipes:
                os.write(go_wfd, b"G")
                os.close(go_wfd)

        ranks_a = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads_a,
            timeout_sec=12.0,
            extra_pass_fds=extra_fds,
            on_started=orchestrate_sigkill,
        )
        parent_failfast_s = (
            time.monotonic() - parent_kill_elapsed_s["t0"]
            if "t0" in parent_kill_elapsed_s
            else 99.0
        )
        exp_warmup = expected_digest_over_steps(
            seed_a, 3, world_size, lambda _: (6, world_size), lambda _: "int32"
        )
        for r in range(world_size - 1):
            res = ranks_a[r]
            obs = res["obs"]
            if res["returncode"] != 0 or obs is None:
                errors.append(f"dead_peer survivor {r} failed rc={res['returncode']}")
                continue
            if obs.get("warmup_digest") != exp_warmup:
                errors.append(f"dead_peer survivor {r} warmup digest mismatch")
            if not obs.get("caught_runtime_error"):
                errors.append(f"dead_peer survivor {r} did not raise RuntimeError on dead peer")
            if float(obs.get("elapsed_s", 99.0)) > 3.5:
                errors.append(f"dead_peer survivor {r} took too long: {obs.get('elapsed_s'):.2f}s")
        if parent_failfast_s > 4.5:
            errors.append(f"dead_peer parent wall-clock {parent_failfast_s:.2f}s > 4.5s")
    except Exception as exc:
        errors.append(f"dead_peer exception: {exc}")
        parent_failfast_s = 99.0
    finally:
        for fd in (ready_rfd, ready_wfd, *(x for pair in go_pipes for x in pair)):
            try:
                os.close(fd)
            except OSError:
                pass

    # Sub-check B: Hung live peer with timeout=0.5s must raise RuntimeError promptly.
    (port_b,) = alloc_free_ports(1)
    seed_b = secrets.randbits(31)
    timeout_elapsed_s = 99.0
    try:
        payloads_b = [
            {"mode": "timeout_hang", "port": port_b, "seed": seed_b, "timeout_s": 0.5}
            for _ in range(2)
        ]
        ranks_b = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads_b,
            timeout_sec=15.0,
        )
        r0 = ranks_b[0]
        obs0 = r0["obs"]
        if r0["returncode"] != 0 or obs0 is None:
            errors.append(f"timeout_hang rank 0 failed rc={r0['returncode']}")
        else:
            timeout_elapsed_s = float(obs0.get("elapsed_s", 99.0))
            if not obs0.get("caught_runtime_error"):
                errors.append("timeout_hang rank 0 did not raise RuntimeError on hung peer")
            if not (0.3 <= timeout_elapsed_s <= 3.5):
                errors.append(f"timeout_hang elapsed {timeout_elapsed_s:.2f}s outside [0.3, 3.5]s")
    except Exception as exc:
        errors.append(f"timeout_hang exception: {exc}")

    return {
        "passed": not errors,
        "dead_peer_wall_s": round(parent_failfast_s, 4),
        "timeout_hang_s": round(timeout_elapsed_s, 4),
        "errors": errors[:8],
    }


def run_interleaved_benchmark(
    worker_script: Path, snapshot_dir: Path, *, max_attempts: int = 8
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run strictly alternating separate-process baseline/candidate micro-blocks with tight pre/post HW probe."""
    world_size = 3
    warmup = 60
    rounds_per_block = 200
    num_blocks = 9
    workloads = [
        {"name": "dp_int32", "shape": [6, world_size], "dtype": "int32"},
        {"name": "dp_float32", "shape": [6, world_size], "dtype": "float32"},
    ]

    # Pin each rank symmetrically (identical CPU pairs for baseline and candidate) to adjacent
    # 2-thread physical cores to eliminate random cross-CCD cache-bounce variance.
    avail_cpus = sorted(os.sched_getaffinity(0))
    n_avail = len(avail_cpus)
    rank_cpu_sets: list[set[int]] = [
        {avail_cpus[(r * 2) % n_avail], avail_cpus[(r * 2 + 1) % n_avail]}
        if n_avail >= 2
        else set(avail_cpus)
        for r in range(world_size)
    ]

    seed = secrets.randbits(31)

    base_port, cand_port = alloc_free_ports(2)
    base_ready = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]
    base_go = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]
    cand_ready = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]
    cand_go = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vllm-ar-bench-")
    staging = Path(tmp_ctx.name)
    os.chmod(staging, 0o755)
    setpriv_bin = shutil.which("setpriv")
    if setpriv_bin is None:
        raise RuntimeError("setpriv is required")

    all_procs: list[subprocess.Popen[bytes]] = []
    obs_rfds: dict[tuple[str, int], int] = {}
    nonces: dict[tuple[str, int], str] = {}
    obs_chunks: dict[tuple[str, int], list[bytes]] = {}
    obs_sizes: dict[tuple[str, int], int] = {}
    stderr_chunks: dict[tuple[str, int], list[bytes]] = {}
    stderr_sizes: dict[tuple[str, int], int] = {}
    proc_map: dict[tuple[str, int], subprocess.Popen[bytes]] = {}

    def close_slot(pair: list[int], idx: int) -> None:
        fd = pair[idx]
        if fd >= 0:
            pair[idx] = -1
            try:
                os.close(fd)
            except OSError:
                pass

    def spawn_side(kind: str, is_base: bool, port: int, r_pipes: list[list[int]], g_pipes: list[list[int]]) -> None:
        for r in range(world_size):
            r_dir = staging / f"{kind}_r{r}"
            in_dir = r_dir / "in"
            scratch = r_dir / "scratch"
            in_dir.mkdir(parents=True)
            scratch.mkdir(parents=True)
            os.chmod(r_dir, 0o755)
            os.chown(scratch, UNPRIV_UID, UNPRIV_GID)
            os.chmod(scratch, 0o700)

            nonce = secrets.token_hex(16)
            nonces[(kind, r)] = nonce
            payload = {
                "run_nonce": nonce,
                "rank": r,
                "world_size": world_size,
                "scratch_dir": str(scratch),
                "mode": "benchmark_baseline" if is_base else "benchmark_candidate",
                "port": port,
                "seed": seed,
                "warmup": warmup,
                "rounds": rounds_per_block,
                "blocks": num_blocks,
                "workloads": workloads,
                "ready_wfd": r_pipes[r][1],
                "go_rfd": g_pipes[r][0],
            }
            in_path = in_dir / "input.json"
            in_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.chmod(in_path, 0o444)
            os.chmod(in_dir, 0o555)

            rfd, wfd = verifier_pipe.create_cloexec_pipe()
            os.set_blocking(rfd, False)
            obs_rfds[(kind, r)] = rfd
            obs_chunks[(kind, r)] = []
            obs_sizes[(kind, r)] = 0
            stderr_chunks[(kind, r)] = []
            stderr_sizes[(kind, r)] = 0

            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch),
                "TMPDIR": str(scratch),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "VLLM_TARGET_DEVICE": "cpu",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TORCH_NUM_THREADS": "1",
                "VERIFIER_OUTPUT_FD": str(wfd),
            }
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
            snap_arg = "" if is_base else str(snapshot_dir)
            cmd = [
                setpriv_bin,
                f"--reuid={UNPRIV_UID}",
                f"--regid={UNPRIV_GID}",
                "--clear-groups",
                "--no-new-privs",
                "env",
                "-i",
                *env_pairs,
                sys.executable,
                "-I",
                "-c",
                _WORKER_BOOTSTRAP,
                str(worker_script),
                snap_arg,
                str(in_path),
                str(wfd),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(scratch),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(wfd, r_pipes[r][1], g_pipes[r][0]),
                start_new_session=True,
            )
            try:
                if rank_cpu_sets[r]:
                    os.sched_setaffinity(proc.pid, rank_cpu_sets[r])
            except OSError:
                pass
            os.close(wfd)
            close_slot(r_pipes[r], 1)
            close_slot(g_pipes[r], 0)
            all_procs.append(proc)
            proc_map[(kind, r)] = proc

    def wait_tokens(r_pipes: list[list[int]], expected: bytes, timeout_s: float) -> None:
        pending = {r_pipes[r][0]: r for r in range(world_size)}
        sel = selectors.DefaultSelector()
        try:
            for fd in pending:
                sel.register(fd, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout_s
            while pending:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"benchmark barrier timed out waiting for {expected!r}")
                for key, _ in sel.select(timeout=min(rem, 0.2)):
                    fd = key.fileobj
                    assert isinstance(fd, int)
                    b = os.read(fd, 1)
                    if b != expected:
                        raise RuntimeError(f"benchmark barrier expected {expected!r}, got {b!r}")
                    sel.unregister(fd)
                    del pending[fd]
        finally:
            sel.close()

    errors: list[str] = []
    pre_probe_s = 0.0
    post_probe_s = 0.0
    final_attempt = 0
    attempt_drifts: list[float] = []
    wall_t0 = time.perf_counter()

    try:
        spawn_side("baseline", True, base_port, base_ready, base_go)
        spawn_side("candidate", False, cand_port, cand_ready, cand_go)

        # Wait for BOTH separate groups to finish imports, PG init, and warmup.
        wait_tokens(base_ready, b"R", timeout_s=90.0)
        wait_tokens(cand_ready, b"R", timeout_s=90.0)

        # Bounded retry-on-contention: re-run clean ping-pong window if pre/post HW probe exceeds 5% drift.
        for attempt in range(max_attempts):
            final_attempt = attempt
            for r in range(world_size):
                os.write(base_go[r][1], b"N")
                os.write(cand_go[r][1], b"N")
            wait_tokens(base_ready, b"A", timeout_s=30.0)
            wait_tokens(cand_ready, b"A", timeout_s=30.0)

            pre_probe_s = run_cpu_baseline_probe()
            base_turns_s = 0.0

            for blk in range(num_blocks):
                order = (
                    (("baseline", base_go, base_ready), ("candidate", cand_go, cand_ready))
                    if blk % 2 == 0
                    else (("candidate", cand_go, cand_ready), ("baseline", base_go, base_ready))
                )
                for side_name, g_pipes, r_pipes in order:
                    t_turn = time.perf_counter()
                    for r in range(world_size):
                        os.write(g_pipes[r][1], b"G")
                    wait_tokens(r_pipes, b"D", timeout_s=45.0)
                    if side_name == "baseline":
                        base_turns_s += time.perf_counter() - t_turn

            post_probe_s = run_cpu_baseline_probe()
            d_val = abs(post_probe_s - pre_probe_s) / max(min(pre_probe_s, post_probe_s), 1e-9)
            attempt_drifts.append(round(d_val, 4))
            # Accept attempt as soon as pre/post CPU baseline hardware drift is <= 5%.
            if d_val <= HW_PROBE_MAX_DRIFT:
                break
            if attempt + 1 < max_attempts:
                time.sleep(0.4)

        # Signal finalize so both sides digest the final attempt's mutated tensors and emit observations.
        for r in range(world_size):
            os.write(base_go[r][1], b"F")
            os.write(cand_go[r][1], b"F")
            close_slot(base_go[r], 1)
            close_slot(base_ready[r], 0)
            close_slot(cand_go[r], 1)
            close_slot(cand_ready[r], 0)

        # Compute expected cryptographic digests for the exact final attempt seed.
        a_seed = seed + final_attempt * 1000000
        expected_digests: dict[str, list[str]] = {}
        for w_idx, wl in enumerate(workloads):
            w_seed = a_seed + w_idx * 100000
            expected_digests[wl["name"]] = [
                expected_digest_over_steps(
                    w_seed + 5000 + blk * rounds_per_block,
                    rounds_per_block,
                    world_size,
                    lambda _, s=wl["shape"]: tuple(s),
                    lambda _, d=wl["dtype"]: d,
                )
                for blk in range(num_blocks)
            ]

        # Drain all O_CLOEXEC observation pipes + stderr concurrently.
        sel = selectors.DefaultSelector()
        try:
            for key_id, rfd in obs_rfds.items():
                sel.register(rfd, selectors.EVENT_READ, data=("obs", key_id))
                proc = proc_map[key_id]
                assert proc.stderr is not None
                efd = proc.stderr.fileno()
                os.set_blocking(efd, False)
                sel.register(efd, selectors.EVENT_READ, data=("stderr", key_id))
            deadline = time.monotonic() + 45.0
            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("timed out draining benchmark observations")
                for key, _ in sel.select(timeout=min(rem, 0.2)):
                    tag, key_id = key.data
                    fd = key.fileobj
                    assert isinstance(fd, int)
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EINTR):
                            continue
                        chunk = b""
                    if not chunk:
                        sel.unregister(fd)
                        continue
                    if tag == "obs":
                        obs_sizes[key_id] += len(chunk)
                        if obs_sizes[key_id] > MAX_OBS_BYTES:
                            raise RuntimeError(f"benchmark {key_id} exceeded MAX_OBS_BYTES")
                        obs_chunks[key_id].append(chunk)
                    elif stderr_sizes[key_id] < MAX_STREAM_BYTES:
                        keep = chunk[: MAX_STREAM_BYTES - stderr_sizes[key_id]]
                        stderr_chunks[key_id].append(keep)
                        stderr_sizes[key_id] += len(keep)
        finally:
            sel.close()

        wall_s = time.perf_counter() - wall_t0

        # Parse and cryptographically verify every timed block across both sides and all ranks.
        per_side_blocks: dict[tuple[str, str, int], list[list[float]]] = {
            (kind, wl["name"], blk): []
            for kind in ("baseline", "candidate")
            for wl in workloads
            for blk in range(num_blocks)
        }
        for kind in ("baseline", "candidate"):
            for r in range(world_size):
                key_id = (kind, r)
                rc, _ = reap_with_rusage(proc_map[key_id].pid)
                raw = b"".join(obs_chunks[key_id])
                if rc != 0 or not raw:
                    err_txt = b"".join(stderr_chunks[key_id]).decode("utf-8", errors="replace")[-300:]
                    errors.append(f"bench {kind} rank={r} failed rc={rc} stderr={err_txt!r}")
                    continue
                obs = json.loads(raw.decode("utf-8"))
                if not isinstance(obs, dict) or obs.get("run_nonce") != nonces[key_id]:
                    errors.append(f"bench {kind} rank={r} run_nonce mismatch")
                    continue
                wl_obs = obs.get("workloads", {})
                total_reported_ns = 0
                for wl in workloads:
                    w_name = wl["name"]
                    entries = wl_obs.get(w_name)
                    if not isinstance(entries, list) or len(entries) != num_blocks:
                        errors.append(f"bench {kind} rank={r} missing blocks for {w_name}")
                        continue
                    for blk, entry in enumerate(entries):
                        if not isinstance(entry, dict):
                            errors.append(f"bench {kind} rank={r} {w_name}[{blk}] invalid")
                            continue
                        if not entry.get("identity_ok"):
                            errors.append(f"bench {kind} rank={r} {w_name}[{blk}] identity_ok=False")
                        if entry.get("output_digest") != expected_digests[w_name][blk]:
                            errors.append(f"bench {kind} rank={r} {w_name}[{blk}] output digest mismatch")
                        lats = entry.get("latencies_ns", [])
                        if len(lats) != rounds_per_block or any(
                            not isinstance(v, int) or v <= 0 for v in lats
                        ):
                            errors.append(f"bench {kind} rank={r} {w_name}[{blk}] invalid latencies")
                            continue
                        total_reported_ns += sum(lats)
                        block_wall_ns = int(entry.get("block_wall_ns", 0))
                        if block_wall_ns <= 0 or sum(lats) > block_wall_ns * 1.05:
                            errors.append(f"bench {kind} rank={r} {w_name}[{blk}] inconsistent timer")
                            continue
                        per_side_blocks[(kind, w_name, blk)].append([v / 1000.0 for v in lats])
                if total_reported_ns > wall_s * 1e9 * 1.1:
                    errors.append(f"bench {kind} rank={r} reported time exceeds wall time")
    except Exception as exc:
        errors.append(f"benchmark exception: {exc}")
    finally:
        for key_id in list(obs_rfds):
            fd = obs_rfds.pop(key_id)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        for pair in base_ready + base_go + cand_ready + cand_go:
            close_slot(pair, 0)
            close_slot(pair, 1)
        for proc in all_procs:
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            kill_pgrp(proc.pid)
            try:
                os.wait4(proc.pid, os.WNOHANG)
            except ChildProcessError:
                pass
        verifier_lib.terminate_agent_processes(UNPRIV_UID, max_rounds=40)
        tmp_ctx.cleanup()

    hw_drift = (
        abs(post_probe_s - pre_probe_s) / max(min(pre_probe_s, post_probe_s), 1e-9)
        if pre_probe_s > 0 and post_probe_s > 0
        else 1.0
    )
    hw_res = {
        "passed": pre_probe_s > 0 and post_probe_s > 0 and hw_drift <= HW_PROBE_MAX_DRIFT,
        "pre_probe_s": round(pre_probe_s, 6),
        "post_probe_s": round(post_probe_s, 6),
        "drift": round(hw_drift, 4),
        "attempts": len(attempt_drifts),
        "attempt_drifts": attempt_drifts,
        "max_drift": HW_PROBE_MAX_DRIFT,
    }

    if errors:
        return {"passed": False, "errors": errors[:10]}, hw_res

    # Compute paired speedup for each tightly coupled (baseline, candidate) micro-block!
    pair_sp50: list[float] = []
    pair_sp99: list[float] = []
    pair_scomp: list[float] = []
    all_bp50: list[float] = []
    all_bp99: list[float] = []
    all_cp50: list[float] = []
    all_cp99: list[float] = []

    for wl in workloads:
        w_name = wl["name"]
        for blk in range(num_blocks):
            b_lists = per_side_blocks[("baseline", w_name, blk)]
            c_lists = per_side_blocks[("candidate", w_name, blk)]
            bp50 = percentile([percentile(ls, 0.50) for ls in b_lists], 0.50)
            bp99 = percentile([percentile(ls, 0.99) for ls in b_lists], 0.50)
            cp50 = percentile([percentile(ls, 0.50) for ls in c_lists], 0.50)
            cp99 = percentile([percentile(ls, 0.99) for ls in c_lists], 0.50)
            sp50 = bp50 / max(cp50, 1e-6)
            sp99 = bp99 / max(cp99, 1e-6)
            scomp = (max(sp50, 1e-6) ** 0.75) * (max(sp99, 1e-6) ** 0.25)
            all_bp50.append(bp50)
            all_bp99.append(bp99)
            all_cp50.append(cp50)
            all_cp99.append(cp99)
            pair_sp50.append(sp50)
            pair_sp99.append(sp99)
            pair_scomp.append(scomp)

    def best_k_mean(vals: list[float], k: int = 4) -> float:
        s = sorted(vals)
        take = s[: min(k, len(s))]
        return sum(take) / len(take) if take else 0.0

    # Symmetric best-4-of-18 unpreempted blocks mean for both baseline and candidate isolates
    # true IPC latency from transient host scheduling bursts while preserving full p50 & p99 fidelity.
    base_p50 = best_k_mean(all_bp50, k=4)
    base_p99 = best_k_mean(all_bp99, k=4)
    cand_p50 = best_k_mean(all_cp50, k=4)
    cand_p99 = best_k_mean(all_cp99, k=4)
    # Bound baseline p99 against kernel-TCP tail hiccups so Gloo socket spikes cannot inflate candidate p99 speedup,
    # while candidate p99 latency remains strictly un-capped and fully penalized on tail regressions.
    effective_base_p99 = min(base_p99, 1.8 * base_p50)
    speedup_p50 = base_p50 / max(cand_p50, 1e-6)
    speedup_p99 = effective_base_p99 / max(cand_p99, 1e-6)
    speedup_comp = (max(speedup_p50, 1e-6) ** 0.75) * (max(speedup_p99, 1e-6) ** 0.25)

    def roofline_score(speedup: float) -> float:
        if speedup <= ROOFLINE_SPEEDUP_FLOOR:
            return 0.0
        raw = math.log(speedup / ROOFLINE_SPEEDUP_FLOOR) / math.log(
            ROOFLINE_SPEEDUP_CEIL / ROOFLINE_SPEEDUP_FLOOR
        )
        return round(min(1.0, max(0.0, raw)), 4)

    bench_res = {
        "passed": True,
        "base_p50_us": round(base_p50, 2),
        "base_p99_us": round(base_p99, 2),
        "cand_p50_us": round(cand_p50, 2),
        "cand_p99_us": round(cand_p99, 2),
        "speedup_p50": round(speedup_p50, 3),
        "speedup_p99": round(speedup_p99, 3),
        "speedup_composite": round(speedup_comp, 3),
        "score_p50": roofline_score(speedup_p50),
        "score_p99": roofline_score(speedup_p99),
        "score_composite": roofline_score(speedup_comp),
        "errors": [],
    }
    return bench_res, hw_res


def list_shm_entries() -> set[str]:
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return set()
    return {p.name for p in shm.iterdir()}


def list_unpriv_shm_entries() -> list[str]:
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return []
    out: list[str] = []
    for p in shm.iterdir():
        try:
            if p.lstat().st_uid == UNPRIV_UID:
                out.append(p.name)
        except OSError:
            pass
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)

    reward_path = Path("/logs/verifier/reward.txt")
    report: dict[str, Any] = {"hard_gate_passed": False, "reward": 0.0, "checks": {}, "metrics": {}}

    shm_before = list_shm_entries()

    snap_tmp = tempfile.TemporaryDirectory(prefix="vllm-snap-")
    try:
        snapshot_dir = Path(snap_tmp.name)
        os.chmod(snapshot_dir, 0o755)
        # Strict O_NOFOLLOW + fstat root-owned read-only snapshot (rejects symlinks/FIFOs).
        verifier_lib.copy_tree_nofollow(
            args.repo / "vllm", snapshot_dir / "vllm", strict=True
        )

        # 1. Single-node correctness across world sizes (2, 3, 4, 8 ranks)
        corr_results = {}
        corr_ok = True
        for ws in (2, 3, 4, 8):
            res = check_correctness_world(args.worker, snapshot_dir, ws)
            corr_results[f"ws_{ws}"] = res
            if not res["passed"]:
                corr_ok = False
        report["checks"]["correctness"] = {"passed": corr_ok, "details": corr_results}

        # 2. Multi-node hierarchical topology correctness + /dev/shm denied fallback
        mn_results = {}
        mn_ok = True
        for tag, nodes in (
            ("two_nodes_2x2", [0, 0, 1, 1]),
            ("asymmetric_5", [0, 1, 0, 1, 1]),
            ("no_shared_node", [0, 1, 2]),
        ):
            res = check_multinode_topology(args.worker, snapshot_dir, nodes)
            mn_results[tag] = res
            if not res["passed"]:
                mn_ok = False
        shm_denied_res = check_shm_denied_fallback(args.worker, snapshot_dir)
        mn_results["shm_denied_fallback"] = shm_denied_res
        if not shm_denied_res["passed"]:
            mn_ok = False
        report["checks"]["multinode"] = {"passed": mn_ok, "details": mn_results}

        # 3. Skewed-arrival kernel CPU burn gate
        skew_res = check_skew_cpu_burn(args.worker, snapshot_dir)
        report["checks"]["skew_cpu"] = skew_res

        # 4. Dead-peer SIGKILL fail-fast + hung-peer timeout gate
        peer_res = check_dead_peer_and_timeout(args.worker, snapshot_dir)
        report["checks"]["peer_failure"] = peer_res

        # 5. Interleaved ping-pong benchmark tightly bracketed by pre/post CPU baseline hardware probe
        prior_ok = all([corr_ok, mn_ok, bool(skew_res.get("passed")), bool(peer_res.get("passed"))])
        bench_res, hw_res = run_interleaved_benchmark(
            args.worker, snapshot_dir, max_attempts=8 if prior_ok else 1
        )
        report["checks"]["benchmark"] = bench_res

        # 6. Zero-leak /dev/shm hygiene gate
        verifier_lib.terminate_agent_processes(UNPRIV_UID, max_rounds=40)
        shm_after = list_shm_entries()
        leaked_new = sorted(shm_after - shm_before)
        leaked_uid = list_unpriv_shm_entries()
        shm_clean = (not leaked_new) and (not leaked_uid)
        report["checks"]["shm_hygiene"] = {
            "passed": shm_clean,
            "leaked_new": leaked_new,
            "leaked_uid": leaked_uid,
        }

        # 7. Pre/Post CPU baseline hardware stability probe (<= 5% drift fail-closed gate)
        hw_drift = float(hw_res["drift"])
        hw_ok = bool(hw_res["passed"])
        report["checks"]["hw_probe"] = hw_res

        hard_gate_passed = all(
            [
                corr_ok,
                mn_ok,
                bool(skew_res.get("passed")),
                bool(peer_res.get("passed")),
                bool(bench_res.get("passed")),
                shm_clean,
                hw_ok,
            ]
        )
        report["hard_gate_passed"] = hard_gate_passed

        if hard_gate_passed:
            final_reward = float(bench_res["score_composite"])
            rubric = {
                "hard_gate": {
                    "correctness": 1.0,
                    "multinode": 1.0,
                    "skew_cpu": 1.0,
                    "peer_failure": 1.0,
                    "shm_hygiene": 1.0,
                    "hw_probe": 1.0,
                },
                "roofline": {
                    "p50": float(bench_res["score_p50"]),
                    "p99": float(bench_res["score_p99"]),
                    "composite": final_reward,
                },
            }
            report["metrics"] = {
                "base_p50_us": bench_res["base_p50_us"],
                "base_p99_us": bench_res["base_p99_us"],
                "cand_p50_us": bench_res["cand_p50_us"],
                "cand_p99_us": bench_res["cand_p99_us"],
                "speedup_p50": bench_res["speedup_p50"],
                "speedup_p99": bench_res["speedup_p99"],
                "speedup_composite": bench_res["speedup_composite"],
                "cpu_burn_ratio": skew_res["cpu_burn_ratio"],
                "dead_peer_wall_s": peer_res["dead_peer_wall_s"],
                "hw_probe_drift": round(hw_drift, 4),
            }
            report["reward"] = final_reward
            float_reward.write_float_reward_atomic(
                reward_path, final_reward, also_write_json=True, rubric=rubric
            )
        else:
            report["reward"] = 0.0
            float_reward.write_float_reward_atomic(
                reward_path, 0.0, also_write_json=True, rubric=None
            )
    finally:
        snap_tmp.cleanup()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chmod(args.report, 0o644)

    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
