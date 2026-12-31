#!/usr/bin/env python3
"""Trusted root-parent verifier for vllm-hierarchical-shm-futex-cpu-allreduce.

Never imports candidate vLLM code. Safely snapshots /workspace/vllm/vllm into a
root-owned read-only tree (`copy_tree_nofollow(..., strict=True)`), spawns real
multi-process unprivileged ranks (`setpriv --no-new-privs`, `env -i`, `python3 -I`)
with strict UID isolation (`uid=65533` for trusted baseline, `uid=65534` for
candidate, strictly non-overlapping execution), delivers independent per-rank
cryptographic secret seeds privately over `O_CLOEXEC` pipes, measures ALL scored
benchmark latency strictly from the root parent's `time.perf_counter_ns()` around
synchronous `G -> D` blocks with in-window raw-byte cryptographic digest
verification, enforces all-`uid=65534` kernel CPU-burn accounting, SIGKILL
dead-peer fail-fast, `/dev/shm` hygiene, and true wall-clock (`time.perf_counter()`)
pre/mid/post CPU hardware stability (`<= 5%` drift), and publishes an atomic
continuous `[0.0, 1.0]` roofline reward + rubric breakdown.
"""

from __future__ import annotations

import argparse
import ctypes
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
import statistics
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

BASELINE_UID = 65533
BASELINE_GID = 65533
CANDIDATE_UID = 65534
CANDIDATE_GID = 65534
MAX_OBS_BYTES = 16 * 1024 * 1024
MAX_STREAM_BYTES = 512 * 1024

# Continuous roofline parameters (calibrated via real Harbor --ci-parity runs).
# Parent-owned wall-clock block timing on 3-rank DP sync:
# Weighted geometric speedup S = (speedup_p50 ** 0.75) * (speedup_p90 ** 0.25).
ROOFLINE_SPEEDUP_FLOOR = 1.30
ROOFLINE_SPEEDUP_CEIL = 24.0
HW_PROBE_MAX_DRIFT = 0.05
HW_PROBE_MAX_PREEMPT_RATIO = 1.15
BASE_IQR_MAX_RATIO = 1.45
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


def make_secret_tensor(
    rank_seed: bytes,
    step: int,
    shape: list[int] | tuple[int, ...],
    dtype_name: str,
    *,
    fractional: bool = False,
) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    key = rank_seed + f":{step}:{tuple(shape)}:{dtype_name}:{int(fractional)}".encode()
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
    rank_seeds: list[bytes],
    step: int,
    shape: list[int] | tuple[int, ...],
    dtype_name: str,
    *,
    fractional: bool = False,
    noncontig: bool = False,
) -> torch.Tensor:
    total = None
    for seed_r in rank_seeds:
        if noncontig:
            base = make_secret_tensor(seed_r, step, (shape[1], shape[0]), dtype_name)
            t = base.t().contiguous().clone()
        else:
            t = make_secret_tensor(seed_r, step, shape, dtype_name, fractional=fractional)
        if total is None:
            total = t.clone()
        else:
            total.add_(t)
    assert total is not None
    return total


def expected_digest_over_steps(
    rank_seeds: list[bytes],
    step_start: int,
    steps: int,
    shape_fn: Any,
    dtype_fn: Any,
) -> str:
    hasher = hashlib.blake2b(digest_size=32)
    for i in range(steps):
        step = step_start + i
        t = expected_sum_tensor(rank_seeds, step, shape_fn(i), dtype_fn(i))
        hasher.update(tensor_bytes(t))
    return hasher.hexdigest()


def expected_chained_block_digest_bytes(
    blk_seeds: list[bytes],
    chain_keys: list[bytes],
    rounds: int,
    shape: tuple[int, ...],
    dtype_name: str,
) -> bytes:
    """Recompute the 32-byte block digest for serially data-dependent chained rounds."""
    world_size = len(blk_seeds)
    cur_tensors = [make_secret_tensor(blk_seeds[r], 0, shape, dtype_name) for r in range(world_size)]
    i16_buf = torch.empty(shape, dtype=torch.int16)
    s_nbytes = i16_buf.numel() * 2
    s_ptr = i16_buf.data_ptr()
    prfs = [hashlib.blake2b(key=chain_keys[r], digest_size=s_nbytes) for r in range(world_size)]

    hasher = hashlib.blake2b(digest_size=32)
    for i in range(rounds):
        total = cur_tensors[0].clone()
        for r in range(1, world_size):
            total.add_(cur_tensors[r])
        raw_out = tensor_bytes(total)
        hasher.update(raw_out)
        if i + 1 < rounds:
            step_tag = i.to_bytes(2, "little")
            for r in range(world_size):
                c = prfs[r].copy()
                c.update(raw_out)
                c.update(step_tag)
                ctypes.memmove(s_ptr, c.digest(), s_nbytes)
                cur_tensors[r].copy_(i16_buf)
    return hasher.digest()


def run_cpu_baseline_probe(mini_samples: int = 5, iters: int = 120000) -> tuple[float, float]:
    """True wall-clock (`time.perf_counter`) + preemption ratio (`wall / cpu`) probe (~200 ms total work).

    Takes the trimmed lower-middle average of 5 deterministic ~40 ms compute mini-samples so
    transient OS scheduler ticks do not spuriously trip the 5% stability gate while both
    temporal drift (`drift > 5%`) and sustained host oversubscription (`wall / cpu > 1.15`)
    are reliably detected regardless of host CPU frequency.
    """
    h = hashlib.sha256
    buf = b"vllm-shm-futex-hw-probe-20261217-vllm-shm-futex-hw-probe-2026121"
    for _ in range(25000):
        h(buf).digest()
    samples: list[tuple[float, float]] = []
    for _ in range(mini_samples):
        w0 = time.perf_counter()
        c0 = time.process_time()
        for _ in range(iters):
            h(buf).digest()
        w_dt = time.perf_counter() - w0
        c_dt = max(time.process_time() - c0, 1e-9)
        samples.append((w_dt, w_dt / c_dt))
    samples.sort(key=lambda pair: pair[0])
    wall_s = float((samples[1][0] + samples[2][0]) / 2.0)
    preempt_ratio = float((samples[1][1] + samples[2][1]) / 2.0)
    return wall_s, preempt_ratio


def read_all_uid_cpu_ticks(target_uid: int) -> int:
    """Sum kernel (utime + stime + cutime + cstime) clock ticks across ALL processes owned by target_uid."""
    total = 0
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        owned = False
        for line in status.splitlines():
            if line.startswith("Uid:"):
                try:
                    uids = {int(v) for v in line.split()[1:]}
                    owned = target_uid in uids
                except ValueError:
                    owned = False
                break
        if not owned:
            continue
        try:
            raw = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rparen = raw.rfind(")")
        if rparen == -1:
            continue
        fields = raw[rparen + 2 :].split()
        if len(fields) >= 15:
            # fields[11]=utime, [12]=stime, [13]=cutime, [14]=cstime
            try:
                total += int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
            except ValueError:
                pass
    return total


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
    rank_seeds: list[bytes],
    uid: int = CANDIDATE_UID,
    gid: int = CANDIDATE_GID,
    timeout_sec: float = 60.0,
    extra_pass_fds: list[tuple[int, ...]] | None = None,
    on_started: Any = None,
) -> list[dict[str, Any]]:
    """Spawn N unprivileged rank processes with private per-rank secret seed pipes and O_CLOEXEC result pipes."""
    world_size = len(rank_payloads)
    assert len(rank_seeds) == world_size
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
            os.chown(scratch, uid, gid)
            os.chmod(scratch, 0o700)

            # Deliver this rank's 16-byte secret seed + 16-byte run nonce over a private O_CLOEXEC pipe
            # (never written to disk in input.json).
            nonce_bytes = os.urandom(16)
            nonce = nonce_bytes.hex()
            run_nonces.append(nonce)
            seed_rfd, seed_wfd = verifier_pipe.create_cloexec_pipe()
            os.write(seed_wfd, rank_seeds[r] + nonce_bytes)
            os.close(seed_wfd)

            payload = {
                "rank": r,
                "world_size": world_size,
                "scratch_dir": str(scratch),
                "seed_rfd": seed_rfd,
                **rank_payloads[r],
            }
            in_path = in_dir / "input.json"
            in_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.chmod(in_path, 0o444)
            os.chmod(in_dir, 0o555)

            rfd, wfd = verifier_pipe.create_cloexec_pipe()
            os.set_blocking(rfd, False)
            obs_rfds.append(rfd)

            pass_fds = [wfd, seed_rfd]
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
                f"--reuid={uid}",
                f"--regid={gid}",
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
            os.close(seed_rfd)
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
        verifier_lib.terminate_agent_processes(uid, max_rounds=40)
        tmp_ctx.cleanup()


def check_correctness_world(
    worker_script: Path, snapshot_dir: Path, world_size: int
) -> dict[str, Any]:
    port, stateless_port = alloc_free_ports(2)
    rank_seeds = [os.urandom(16) for _ in range(world_size)]
    steps = 12
    dtypes = ["int8", "uint8", "int16", "int32", "int64", "float16", "float32", "float64"]
    payloads = [
        {
            "mode": "correctness",
            "port": port,
            "stateless_port": stateless_port,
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
            rank_seeds=rank_seeds,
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

    exp_coord = expected_digest_over_steps(
        rank_seeds, 0, steps, lambda _: (6, world_size), lambda _: "int32"
    )
    exp_dtypes = {
        dt: hashlib.blake2b(
            tensor_bytes(expected_sum_tensor(rank_seeds, 100 + idx, (6, world_size), dt)),
            digest_size=32,
        ).hexdigest()
        for idx, dt in enumerate(dtypes)
    }
    exp_large = hashlib.blake2b(
        tensor_bytes(expected_sum_tensor(rank_seeds, 300, (2048, 2), "int32")),
        digest_size=32,
    ).hexdigest()
    exp_noncontig = hashlib.blake2b(
        tensor_bytes(
            expected_sum_tensor(rank_seeds, 301, (6, world_size), "int32", noncontig=True)
        ),
        digest_size=32,
    ).hexdigest()
    exp_bf16 = hashlib.blake2b(
        tensor_bytes(expected_sum_tensor(rank_seeds, 302, (6, world_size), "bfloat16")),
        digest_size=32,
    ).hexdigest()
    exp_stateless = expected_digest_over_steps(
        rank_seeds,
        400,
        6,
        lambda _: (6, world_size),
        lambda s: "int32" if s % 2 == 0 else "float32",
    )
    exp_frac = {
        dt: expected_sum_tensor(rank_seeds, 200 + idx, (6, world_size), dt, fractional=True)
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
    rank_seeds = [os.urandom(16) for _ in range(world_size)]
    steps = 20
    run_tag = f"vllm_vnode_{secrets.token_hex(6)}"
    vnode_dirs: dict[int, Path] = {}
    errors: list[str] = []

    try:
        for nid in sorted(set(nodes)):
            d = Path("/dev/shm") / f"{run_tag}_n{nid}"
            d.mkdir(mode=0o700, exist_ok=False)
            os.chown(d, CANDIDATE_UID, CANDIDATE_GID)
            vnode_dirs[nid] = d

        payloads = [
            {
                "mode": "multinode",
                "port": port,
                "nodes": nodes,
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
                rank_seeds=rank_seeds,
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
        if not errors and len(ranks) == world_size:
            dtypes = ("int32", "int64", "float32", "float64")
            exp_digest = expected_digest_over_steps(
                rank_seeds,
                0,
                steps,
                lambda s: (2048, 2) if s % 5 == 4 else (7, world_size),
                lambda s: dtypes[s % 4],
            )
            exp_frac = {
                dt: expected_sum_tensor(rank_seeds, 900 + idx, (6, world_size), dt, fractional=True)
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
    world_size = 2
    rank_seeds = [os.urandom(16) for _ in range(world_size)]
    payloads = [{"mode": "shm_denied", "port": port} for _ in range(world_size)]
    try:
        ranks = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads,
            rank_seeds=rank_seeds,
            timeout_sec=45.0,
        )
    except Exception as exc:
        return {"passed": False, "errors": [f"shm_denied launch failed: {exc}"]}
    exp_digest = expected_digest_over_steps(
        rank_seeds, 0, 4, lambda _: (6, world_size), lambda _: "int32"
    )
    errors: list[str] = []
    for res in ranks:
        if res["returncode"] != 0 or res["obs"] is None:
            errors.append(f"rank {res['rank']} failed rc={res['returncode']}")
        elif not res["obs"].get("identity_ok") or res["obs"].get("digest") != exp_digest:
            errors.append(f"rank {res['rank']} shm_denied digest mismatch")
    return {"passed": not errors, "errors": errors[:5]}


def check_skew_cpu_burn(worker_script: Path, snapshot_dir: Path) -> dict[str, Any]:
    """Measure kernel CPU ticks across ALL uid=65534 processes strictly across the skewed collective loop."""
    world_size = 4
    warmup = 15
    rounds = 40
    skew_ms = 10.0
    clk_tck = float(os.sysconf("SC_CLK_TCK"))

    (port,) = alloc_free_ports(1)
    rank_seeds = [os.urandom(16) for _ in range(world_size)]
    ready_pipes = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]
    go_pipes = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]
    uid_ticks: dict[str, int] = {}
    errors: list[str] = []

    def close_slot(pair: list[int], idx: int) -> None:
        fd = pair[idx]
        if fd >= 0:
            pair[idx] = -1
            try:
                os.close(fd)
            except OSError:
                pass

    try:
        payloads = [
            {
                "mode": "skew_cpu",
                "port": port,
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
                close_slot(ready_pipes[r], 1)
                close_slot(go_pipes[r], 0)
            wait_all_bytes(b"S", timeout_s=30.0)
            # Sum utime+stime+cutime+cstime across ALL uid=65534 processes so forked helpers cannot evade accounting.
            uid_ticks["start"] = read_all_uid_cpu_ticks(CANDIDATE_UID)
            for r in range(world_size):
                os.write(go_pipes[r][1], b"G")
            wait_all_bytes(b"E", timeout_s=30.0)
            uid_ticks["end"] = read_all_uid_cpu_ticks(CANDIDATE_UID)
            for r in range(world_size):
                os.write(go_pipes[r][1], b"D")
                close_slot(go_pipes[r], 1)
                close_slot(ready_pipes[r], 0)

        ranks = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads,
            rank_seeds=rank_seeds,
            timeout_sec=60.0,
            extra_pass_fds=extra_fds,
            on_started=orchestrate_skew,
        )
        exp_digest = expected_digest_over_steps(
            rank_seeds, 5000, rounds, lambda _: (6, world_size), lambda _: "int32"
        )
        for res in ranks:
            if res["returncode"] != 0 or res["obs"] is None:
                errors.append(f"skew rank {res['rank']} failed rc={res['returncode']}")
            elif not res["obs"].get("identity_ok") or res["obs"].get("digest") != exp_digest:
                errors.append(f"skew rank {res['rank']} digest mismatch")
        if errors or "start" not in uid_ticks or "end" not in uid_ticks:
            return {"passed": False, "errors": errors or ["missing all-uid proc stat snapshots"]}

        loop_cpu_s = max(0, uid_ticks["end"] - uid_ticks["start"]) / clk_tck
        total_wait_s = rounds * (world_size - 1) * (skew_ms / 1000.0)
        burn_ratio = loop_cpu_s / total_wait_s
        passed = burn_ratio <= SKEW_CPU_BURN_MAX_RATIO
        if not passed:
            errors.append(
                f"skewed CPU burn ratio {burn_ratio:.3f} exceeds max {SKEW_CPU_BURN_MAX_RATIO:.2f} "
                f"(all_uid_cpu_s={loop_cpu_s:.4f}, total_wait_s={total_wait_s:.4f})"
            )
        return {
            "passed": passed,
            "all_uid_cpu_s": round(loop_cpu_s, 4),
            "total_wait_s": round(total_wait_s, 4),
            "cpu_burn_ratio": round(burn_ratio, 4),
            "errors": errors,
        }
    except Exception as exc:
        return {"passed": False, "errors": [f"skew_cpu exception: {exc}"]}
    finally:
        for pair in ready_pipes + go_pipes:
            close_slot(pair, 0)
            close_slot(pair, 1)


def check_dead_peer_and_timeout(worker_script: Path, snapshot_dir: Path) -> dict[str, Any]:
    errors: list[str] = []

    world_size = 4
    (port_a,) = alloc_free_ports(1)
    rank_seeds_a = [os.urandom(16) for _ in range(world_size)]
    ready_pair = list(verifier_pipe.create_cloexec_pipe())
    go_pipes = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size - 1)]
    parent_kill_elapsed_s: dict[str, float] = {}

    def close_slot(pair: list[int], idx: int) -> None:
        fd = pair[idx]
        if fd >= 0:
            pair[idx] = -1
            try:
                os.close(fd)
            except OSError:
                pass

    try:
        payloads_a = []
        extra_fds: list[tuple[int, ...]] = []
        for r in range(world_size):
            if r == world_size - 1:
                payloads_a.append(
                    {
                        "mode": "dead_peer",
                        "port": port_a,
                        "sync_fd": ready_pair[1],
                        "is_victim": True,
                    }
                )
                extra_fds.append((ready_pair[1],))
            else:
                go_rfd = go_pipes[r][0]
                payloads_a.append(
                    {
                        "mode": "dead_peer",
                        "port": port_a,
                        "sync_fd": go_rfd,
                        "is_victim": False,
                    }
                )
                extra_fds.append((go_rfd,))

        def orchestrate_sigkill(procs: list[subprocess.Popen[bytes]]) -> None:
            close_slot(ready_pair, 1)
            for gp in go_pipes:
                close_slot(gp, 0)
            sel = selectors.DefaultSelector()
            try:
                sel.register(ready_pair[0], selectors.EVENT_READ)
                ev = sel.select(timeout=15.0)
                if not ev:
                    for p in procs:
                        kill_pgrp(p.pid)
                    raise TimeoutError("victim rank never signaled ready")
                b = os.read(ready_pair[0], 1)
                if b != b"R":
                    raise RuntimeError(f"unexpected ready byte: {b!r}")
            finally:
                sel.close()
                close_slot(ready_pair, 0)

            victim_pid = procs[world_size - 1].pid
            os.kill(victim_pid, signal.SIGKILL)
            reap_with_rusage(victim_pid, timeout_s=5.0)
            parent_kill_elapsed_s["t0"] = time.monotonic()
            for gp in go_pipes:
                os.write(gp[1], b"G")
                close_slot(gp, 1)

        ranks_a = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads_a,
            rank_seeds=rank_seeds_a,
            timeout_sec=30.0,
            extra_pass_fds=extra_fds,
            on_started=orchestrate_sigkill,
        )
        parent_failfast_s = (
            time.monotonic() - parent_kill_elapsed_s["t0"]
            if "t0" in parent_kill_elapsed_s
            else 99.0
        )
        exp_warmup = expected_digest_over_steps(
            rank_seeds_a, 0, 3, lambda _: (6, world_size), lambda _: "int32"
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
        close_slot(ready_pair, 0)
        close_slot(ready_pair, 1)
        for gp in go_pipes:
            close_slot(gp, 0)
            close_slot(gp, 1)

    (port_b,) = alloc_free_ports(1)
    rank_seeds_b = [os.urandom(16) for _ in range(2)]
    timeout_elapsed_s = 99.0
    to_pipe = list(verifier_pipe.create_cloexec_pipe())
    parent_to_wall: dict[str, float] = {}
    try:
        payloads_b = [
            {"mode": "timeout_hang", "port": port_b, "timeout_s": 0.5, "sync_wfd": to_pipe[1]},
            {"mode": "timeout_hang", "port": port_b, "timeout_s": 0.5, "sync_wfd": -1},
        ]

        def observe_timeout_wall(procs: list[subprocess.Popen[bytes]]) -> None:
            close_slot(to_pipe, 1)
            sel = selectors.DefaultSelector()
            try:
                sel.register(to_pipe[0], selectors.EVENT_READ)
                if not sel.select(timeout=10.0):
                    raise TimeoutError("timeout_hang rank 0 never reached timed collective")
                b0 = os.read(to_pipe[0], 1)
                if b0 != b"R":
                    raise RuntimeError(f"timeout_hang unexpected start token {b0!r}")
                t_start = time.monotonic()
                if not sel.select(timeout=6.0):
                    raise TimeoutError("timeout_hang rank 0 did not raise within 6.0s")
                b1 = os.read(to_pipe[0], 1)
                if b1 != b"E":
                    raise RuntimeError(f"timeout_hang unexpected end token {b1!r}")
                parent_to_wall["elapsed_s"] = time.monotonic() - t_start
            finally:
                sel.close()
                close_slot(to_pipe, 0)

        ranks_b = launch_rank_group(
            worker_script=worker_script,
            snapshot_dir=snapshot_dir,
            rank_payloads=payloads_b,
            rank_seeds=rank_seeds_b,
            timeout_sec=15.0,
            extra_pass_fds=[(to_pipe[1],), ()],
            on_started=observe_timeout_wall,
        )
        r0 = ranks_b[0]
        obs0 = r0["obs"]
        if r0["returncode"] != 0 or obs0 is None:
            errors.append(f"timeout_hang rank 0 failed rc={r0['returncode']}")
        else:
            timeout_elapsed_s = float(parent_to_wall.get("elapsed_s", 99.0))
            if not obs0.get("caught_runtime_error"):
                errors.append("timeout_hang rank 0 did not raise RuntimeError on hung peer")
            if not (0.3 <= timeout_elapsed_s <= 3.5):
                errors.append(
                    f"timeout_hang parent wall {timeout_elapsed_s:.2f}s outside [0.3, 3.5]s"
                )
    except Exception as exc:
        errors.append(f"timeout_hang exception: {exc}")
    finally:
        close_slot(to_pipe, 0)
        close_slot(to_pipe, 1)

    return {
        "passed": not errors,
        "dead_peer_wall_s": round(parent_failfast_s, 4),
        "timeout_hang_s": round(timeout_elapsed_s, 4),
        "errors": errors[:8],
    }


def run_benchmark_side(
    *,
    kind: str,
    is_base: bool,
    worker_script: Path,
    snapshot_dir: Path | None,
    world_size: int,
    warmup: int,
    rounds_per_block: int,
    num_blocks: int,
    workloads: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run ONE isolated side (baseline uid=65533 OR candidate uid=65534) strictly non-overlapping.

    Measures ALL block latencies exclusively from the trusted root parent's `time.perf_counter_ns()`
    around synchronous `G -> D` execution, using fresh per-rank cryptographic secrets delivered
    privately to each rank before every block and verifying 32-byte in-window output digests.
    """
    uid = BASELINE_UID if is_base else CANDIDATE_UID
    gid = BASELINE_GID if is_base else CANDIDATE_GID
    (port,) = alloc_free_ports(1)
    ready_pipes = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]
    go_pipes = [list(verifier_pipe.create_cloexec_pipe()) for _ in range(world_size)]

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"vllm-ar-{kind}-")
    staging = Path(tmp_ctx.name)
    os.chmod(staging, 0o755)
    setpriv_bin = shutil.which("setpriv")
    if setpriv_bin is None:
        raise RuntimeError("setpriv is required")

    procs: list[subprocess.Popen[bytes]] = []
    obs_rfds: list[int] = []
    nonces: list[str] = []
    obs_chunks: list[list[bytes]] = [[] for _ in range(world_size)]
    obs_sizes: list[int] = [0] * world_size
    stderr_chunks: list[list[bytes]] = [[] for _ in range(world_size)]
    stderr_sizes: list[int] = [0] * world_size

    def close_slot(pair: list[int], idx: int) -> None:
        fd = pair[idx]
        if fd >= 0:
            pair[idx] = -1
            try:
                os.close(fd)
            except OSError:
                pass

    def wait_exact_all(nbytes: int, timeout_s: float) -> list[bytes]:
        bufs: list[bytearray] = [bytearray() for _ in range(world_size)]
        pending = {ready_pipes[r][0]: r for r in range(world_size)}
        sel = selectors.DefaultSelector()
        try:
            for fd in pending:
                sel.register(fd, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout_s
            while pending:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"{kind} barrier timed out waiting for {nbytes} bytes")
                for key, _ in sel.select(timeout=min(rem, 0.2)):
                    fd = key.fileobj
                    assert isinstance(fd, int)
                    r = pending[fd]
                    need = nbytes - len(bufs[r])
                    chunk = os.read(fd, need)
                    if not chunk:
                        raise RuntimeError(f"{kind} rank {r} closed control pipe prematurely")
                    bufs[r].extend(chunk)
                    if len(bufs[r]) >= nbytes:
                        sel.unregister(fd)
                        del pending[fd]
        finally:
            sel.close()
        return [bytes(b) for b in bufs]

    errors: list[str] = []
    per_round_us: list[float] = []

    try:
        for r in range(world_size):
            r_dir = staging / f"r{r}"
            in_dir = r_dir / "in"
            scratch = r_dir / "scratch"
            in_dir.mkdir(parents=True)
            scratch.mkdir(parents=True)
            os.chmod(r_dir, 0o755)
            os.chown(scratch, uid, gid)
            os.chmod(scratch, 0o700)

            nonce_bytes = os.urandom(16)
            nonce = nonce_bytes.hex()
            nonces.append(nonce)
            seed_rfd, seed_wfd = verifier_pipe.create_cloexec_pipe()
            os.write(seed_wfd, os.urandom(16) + nonce_bytes)
            os.close(seed_wfd)

            payload = {
                "rank": r,
                "world_size": world_size,
                "scratch_dir": str(scratch),
                "seed_rfd": seed_rfd,
                "mode": "benchmark_baseline" if is_base else "benchmark_candidate",
                "port": port,
                "warmup": warmup,
                "rounds": rounds_per_block,
                "workloads": workloads,
                "ready_wfd": ready_pipes[r][1],
                "go_rfd": go_pipes[r][0],
            }
            in_path = in_dir / "input.json"
            in_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.chmod(in_path, 0o444)
            os.chmod(in_dir, 0o555)

            rfd, wfd = verifier_pipe.create_cloexec_pipe()
            os.set_blocking(rfd, False)
            obs_rfds.append(rfd)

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
                f"--reuid={uid}",
                f"--regid={gid}",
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
                pass_fds=(wfd, seed_rfd, ready_pipes[r][1], go_pipes[r][0]),
                start_new_session=True,
            )
            os.close(wfd)
            os.close(seed_rfd)
            close_slot(ready_pipes[r], 1)
            close_slot(go_pipes[r], 0)
            procs.append(proc)

        # Wait for all ranks to finish imports, PG setup, and warmup.
        ready_tokens = wait_exact_all(1, timeout_s=90.0)
        if any(tok != b"R" for tok in ready_tokens):
            raise RuntimeError(f"{kind} unexpected ready tokens: {ready_tokens!r}")

        total_blocks = num_blocks * len(workloads)
        pending_verifications: list[tuple[int, str, tuple[int, ...], str, list[bytes], list[bytes], list[bytes]]] = []
        for blk in range(num_blocks):
            for w_idx, wl in enumerate(workloads):
                shape = tuple(wl["shape"])
                dt = str(wl["dtype"])
                # Generate fresh private round-0 seeds and per-rank chain PRF keys for THIS block only.
                blk_seeds = [os.urandom(16) for _ in range(world_size)]
                chain_keys = [os.urandom(16) for _ in range(world_size)]
                # Phase P: send private round-0 seed + chain key and wait for single-tensor prepare ack `A`.
                w_byte = bytes([w_idx])
                for r in range(world_size):
                    os.write(go_pipes[r][1], b"P" + w_byte + blk_seeds[r] + chain_keys[r])
                ack_a = wait_exact_all(1, timeout_s=30.0)
                if any(tok != b"A" for tok in ack_a):
                    raise RuntimeError(f"{kind} unexpected prepare acks: {ack_a!r}")

                # Phase G -> D: PARENT-OWNED WALL-CLOCK TIMING over serially chained rounds!
                t0 = time.perf_counter_ns()
                for r in range(world_size):
                    os.write(go_pipes[r][1], b"G")
                acks = wait_exact_all(33, timeout_s=45.0)
                t1 = time.perf_counter_ns()
                elapsed_ns = t1 - t0

                pending_verifications.append((blk, str(wl["name"]), shape, dt, blk_seeds, chain_keys, acks))
                per_round_us.append((elapsed_ns / rounds_per_block) / 1000.0)

        # Tell ranks to exit cleanly before computing reference digests in root parent
        # (eliminates inter-block idle sleep while still verifying 100% of timed block digests).
        for r in range(world_size):
            os.write(go_pipes[r][1], b"F")
            close_slot(go_pipes[r], 1)
            close_slot(ready_pipes[r], 0)

        for blk, wl_name, shape, dt, blk_seeds, chain_keys, acks in pending_verifications:
            exp_digest = expected_chained_block_digest_bytes(
                blk_seeds, chain_keys, rounds_per_block, shape, dt
            )
            for r, ack in enumerate(acks):
                if ack[0:1] != b"D":
                    errors.append(f"{kind} blk={blk} wl={wl_name} rank={r} identity/type check failed")
                elif ack[1:33] != exp_digest:
                    errors.append(f"{kind} blk={blk} wl={wl_name} rank={r} digest mismatch")

        sel = selectors.DefaultSelector()
        try:
            for r in range(world_size):
                sel.register(obs_rfds[r], selectors.EVENT_READ, data=("obs", r))
                assert procs[r].stderr is not None
                efd = procs[r].stderr.fileno()
                os.set_blocking(efd, False)
                sel.register(efd, selectors.EVENT_READ, data=("stderr", r))
            deadline = time.monotonic() + 30.0
            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"{kind} timed out draining exit observations")
                for key, _ in sel.select(timeout=min(rem, 0.2)):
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
                            raise RuntimeError(f"{kind} rank {r} exceeded MAX_OBS_BYTES")
                        obs_chunks[r].append(chunk)
                    elif stderr_sizes[r] < MAX_STREAM_BYTES:
                        keep = chunk[: MAX_STREAM_BYTES - stderr_sizes[r]]
                        stderr_chunks[r].append(keep)
                        stderr_sizes[r] += len(keep)
        finally:
            sel.close()

        for r, proc in enumerate(procs):
            rc, _ = reap_with_rusage(proc.pid)
            raw = b"".join(obs_chunks[r])
            if rc != 0 or not raw:
                err_txt = b"".join(stderr_chunks[r]).decode("utf-8", errors="replace")[-300:]
                errors.append(f"{kind} rank {r} exited rc={rc} stderr={err_txt!r}")
                continue
            obs = json.loads(raw.decode("utf-8"))
            if not isinstance(obs, dict) or obs.get("run_nonce") != nonces[r]:
                errors.append(f"{kind} rank {r} run_nonce mismatch")
            elif obs.get("blocks_completed") != total_blocks:
                errors.append(
                    f"{kind} rank {r} completed {obs.get('blocks_completed')} != {total_blocks} blocks"
                )
    except Exception as exc:
        errors.append(f"{kind} exception: {exc}")
    finally:
        for fd in obs_rfds:
            try:
                os.close(fd)
            except OSError:
                pass
        for pair in ready_pipes + go_pipes:
            close_slot(pair, 0)
            close_slot(pair, 1)
        for proc in procs:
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
        # Strictly reap ALL processes of this side's UID before returning (guarantees zero overlap).
        verifier_lib.terminate_agent_processes(uid, max_rounds=40)
        tmp_ctx.cleanup()

    return {
        "passed": not errors and len(per_round_us) == num_blocks * len(workloads),
        "per_round_us": per_round_us,
        "errors": errors[:10],
    }


def run_isolated_benchmark(
    worker_script: Path, snapshot_dir: Path, *, max_attempts: int = 8
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run strictly non-overlapping UID-isolated alternating benchmark (base 65533 <-> cand 65534).

    Executes 3 alternating non-overlapping pairs (`base_0 -> cand_0 -> base_1 -> cand_1 -> base_2 -> cand_2`),
    fully reaping each side's UID before spawning the next side. Brackets the entire run with true wall-clock
    (`time.perf_counter`) CPU baseline hardware probes (<= 5% drift) and baseline stability checks.
    """
    world_size = 3
    warmup = 35
    rounds_per_block = 40
    num_pairs = 6
    blocks_per_wl_per_pair = 4  # 6 pairs x 4 x 2 workloads = 48 blocks (1,920 verified timed rounds per side)
    workloads = [
        {"name": "dp_int32", "shape": [6, world_size], "dtype": "int32"},
        {"name": "dp_float32", "shape": [6, world_size], "dtype": "float32"},
    ]

    attempt_drifts: list[float] = []
    attempt_reasons: list[str] = []
    final_base_blocks: list[float] = []
    final_cand_blocks: list[float] = []
    final_raw_pairs: list[tuple[list[float], list[float]]] = []
    final_errors: list[str] = []
    final_probes: list[float] = []
    final_preempt_ratios: list[float] = []
    final_hw_drift = 1.0
    final_max_preempt = 99.0
    final_base_iqr = 99.0
    stable = False

    for attempt in range(max_attempts):
        w0, pr0 = run_cpu_baseline_probe()
        probes: list[float] = [w0]
        preempt_ratios: list[float] = [pr0]
        base_blocks: list[float] = []
        cand_blocks: list[float] = []
        raw_pairs: list[tuple[list[float], list[float]]] = []
        errors: list[str] = []
        exec_failed = False

        for p_idx in range(num_pairs):
            b_res = run_benchmark_side(
                kind=f"baseline_{p_idx}",
                is_base=True,
                worker_script=worker_script,
                snapshot_dir=None,
                world_size=world_size,
                warmup=warmup,
                rounds_per_block=rounds_per_block,
                num_blocks=blocks_per_wl_per_pair,
                workloads=workloads,
            )
            if not b_res["passed"]:
                errors.extend(b_res.get("errors", ["baseline failed"]))
                exec_failed = True
                break
            b_us = b_res["per_round_us"]
            base_blocks.extend(b_us)

            c_res = run_benchmark_side(
                kind=f"candidate_{p_idx}",
                is_base=False,
                worker_script=worker_script,
                snapshot_dir=snapshot_dir,
                world_size=world_size,
                warmup=warmup,
                rounds_per_block=rounds_per_block,
                num_blocks=blocks_per_wl_per_pair,
                workloads=workloads,
            )
            if not c_res["passed"]:
                errors.extend(c_res.get("errors", ["candidate failed"]))
                exec_failed = True
                break
            c_us = c_res["per_round_us"]
            cand_blocks.extend(c_us)
            raw_pairs.append((b_us, c_us))
            if p_idx == num_pairs // 2 - 1 or p_idx == num_pairs - 1:
                wp, prp = run_cpu_baseline_probe()
                probes.append(wp)
                preempt_ratios.append(prp)

        final_base_blocks = base_blocks
        final_cand_blocks = cand_blocks
        final_raw_pairs = raw_pairs
        final_errors = errors
        final_probes = probes
        final_preempt_ratios = preempt_ratios
        final_hw_drift = (
            (max(probes) - min(probes)) / min(probes)
            if probes and all(p > 0 for p in probes)
            else 1.0
        )
        final_max_preempt = max(preempt_ratios) if preempt_ratios else 99.0
        attempt_drifts.append(round(final_hw_drift, 4))

        if exec_failed:
            attempt_reasons.append("execution_error")
            break

        b_p25 = percentile(base_blocks, 0.25)
        b_p75 = percentile(base_blocks, 0.75)
        final_base_iqr = b_p75 / max(b_p25, 1e-6)

        hw_ok_now = (
            all(p > 0 for p in probes)
            and final_hw_drift <= HW_PROBE_MAX_DRIFT
            and final_max_preempt <= HW_PROBE_MAX_PREEMPT_RATIO
        )
        iqr_ok_now = final_base_iqr <= BASE_IQR_MAX_RATIO
        if hw_ok_now and iqr_ok_now:
            stable = True
            attempt_reasons.append("ok")
            break
        parts = []
        if final_hw_drift > HW_PROBE_MAX_DRIFT:
            parts.append(f"hw_drift={final_hw_drift:.3f}")
        if final_max_preempt > HW_PROBE_MAX_PREEMPT_RATIO:
            parts.append(f"preempt={final_max_preempt:.3f}")
        if not iqr_ok_now:
            parts.append(f"base_iqr={final_base_iqr:.3f}")
        attempt_reasons.append(",".join(parts))
        if attempt + 1 < max_attempts:
            time.sleep(1.5)

    hw_res = {
        "passed": stable,
        "probes_wall_s": [round(p, 6) for p in final_probes],
        "preempt_ratios": [round(r, 4) for r in final_preempt_ratios],
        "drift": round(final_hw_drift, 4),
        "max_preempt_ratio": round(final_max_preempt, 4),
        "base_iqr_ratio": round(final_base_iqr, 4),
        "attempts": len(attempt_drifts),
        "attempt_drifts": attempt_drifts,
        "attempt_reasons": attempt_reasons,
        "max_drift": HW_PROBE_MAX_DRIFT,
    }

    expected_blocks = num_pairs * blocks_per_wl_per_pair * len(workloads)
    if (
        final_errors
        or len(final_base_blocks) != expected_blocks
        or len(final_cand_blocks) != expected_blocks
        or len(final_raw_pairs) != num_pairs
    ):
        return {"passed": False, "errors": final_errors[:10] or ["incomplete benchmark blocks"]}, hw_res

    # Cap per-pair baseline p25 by 1.08x global_base_p25 so a transient slow baseline pair
    # can never inflate paired speedup (prevents false positive speedups on stock baseline or
    # inflated roofline scores on fast candidates), while keeping candidate latency uncapped.
    base_p25 = percentile(final_base_blocks, 0.25)
    base_p50 = percentile(final_base_blocks, 0.50)
    base_p90 = percentile(final_base_blocks, 0.90)
    cand_p25 = percentile(final_cand_blocks, 0.25)
    cand_p50 = percentile(final_cand_blocks, 0.50)
    cand_p90 = percentile(final_cand_blocks, 0.90)

    final_pair_speedups: list[dict[str, float]] = []
    for b_us, c_us in final_raw_pairs:
        bp25 = min(percentile(b_us, 0.25), 1.08 * base_p25)
        bp50 = min(percentile(b_us, 0.50), 1.15 * bp25)
        bp90 = min(percentile(b_us, 0.90), 1.35 * bp25)
        cp25 = percentile(c_us, 0.25)
        cp50 = percentile(c_us, 0.50)
        cp90 = percentile(c_us, 0.90)
        sp25 = bp25 / max(cp25, 1e-6)
        sp50 = bp50 / max(cp50, 1e-6)
        sp90 = bp90 / max(cp90, 1e-6)
        scomp = (max(sp25, 1e-6) ** 0.40) * (max(sp50, 1e-6) ** 0.40) * (max(sp90, 1e-6) ** 0.20)
        final_pair_speedups.append(
            {
                "p25": round(sp25, 3),
                "p50": round(sp50, 3),
                "p90": round(sp90, 3),
                "comp": round(scomp, 3),
            }
        )

    # True median across all 6 strictly non-overlapping alternating pairs.
    speedup_p25 = float(statistics.median(float(p["p25"]) for p in final_pair_speedups))
    speedup_p50 = float(statistics.median(float(p["p50"]) for p in final_pair_speedups))
    speedup_p90 = float(statistics.median(float(p["p90"]) for p in final_pair_speedups))
    speedup_comp = float(statistics.median(float(p["comp"]) for p in final_pair_speedups))

    def roofline_score(speedup: float) -> float:
        if speedup <= ROOFLINE_SPEEDUP_FLOOR:
            return 0.0
        raw = math.log(speedup / ROOFLINE_SPEEDUP_FLOOR) / math.log(
            ROOFLINE_SPEEDUP_CEIL / ROOFLINE_SPEEDUP_FLOOR
        )
        return round(min(1.0, max(0.0, raw)), 4)

    bench_res = {
        "passed": True,
        "pair_speedups": final_pair_speedups,
        "base_p25_us": round(base_p25, 2),
        "base_p50_us": round(base_p50, 2),
        "base_p90_us": round(base_p90, 2),
        "cand_p25_us": round(cand_p25, 2),
        "cand_p50_us": round(cand_p50, 2),
        "cand_p90_us": round(cand_p90, 2),
        "speedup_p25": round(speedup_p25, 3),
        "speedup_p50": round(speedup_p50, 3),
        "speedup_p90": round(speedup_p90, 3),
        "speedup_composite": round(speedup_comp, 3),
        "score_p25": roofline_score(speedup_p25),
        "score_p50": roofline_score(speedup_p50),
        "score_p90": roofline_score(speedup_p90),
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
            if p.lstat().st_uid in (BASELINE_UID, CANDIDATE_UID):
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
        verifier_lib.copy_tree_nofollow(args.repo / "vllm", snapshot_dir / "vllm", strict=True)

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

        # 3. Skewed-arrival all-uid=65534 kernel CPU burn gate
        skew_res = check_skew_cpu_burn(args.worker, snapshot_dir)
        report["checks"]["skew_cpu"] = skew_res

        # 4. Dead-peer SIGKILL fail-fast + hung-peer timeout gate
        peer_res = check_dead_peer_and_timeout(args.worker, snapshot_dir)
        report["checks"]["peer_failure"] = peer_res

        # 5. Strictly non-overlapping UID-isolated parent-timed benchmark + wall-clock HW probe
        prior_ok = all([corr_ok, mn_ok, bool(skew_res.get("passed")), bool(peer_res.get("passed"))])
        bench_res, hw_res = run_isolated_benchmark(
            args.worker, snapshot_dir, max_attempts=8 if prior_ok else 1
        )
        report["checks"]["benchmark"] = bench_res

        # 6. Zero-leak /dev/shm hygiene gate
        verifier_lib.terminate_agent_processes(BASELINE_UID, max_rounds=40)
        verifier_lib.terminate_agent_processes(CANDIDATE_UID, max_rounds=40)
        shm_after = list_shm_entries()
        leaked_new = sorted(shm_after - shm_before)
        leaked_uid = list_unpriv_shm_entries()
        shm_clean = (not leaked_new) and (not leaked_uid)
        report["checks"]["shm_hygiene"] = {
            "passed": shm_clean,
            "leaked_new": leaked_new,
            "leaked_uid": leaked_uid,
        }

        # 7. Wall-clock CPU baseline hardware stability probe (<= 5% drift fail-closed gate)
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
                    "p25": float(bench_res["score_p25"]),
                    "p50": float(bench_res["score_p50"]),
                    "p90": float(bench_res["score_p90"]),
                    "composite": final_reward,
                },
            }
            report["metrics"] = {
                "base_p25_us": bench_res["base_p25_us"],
                "base_p50_us": bench_res["base_p50_us"],
                "base_p90_us": bench_res["base_p90_us"],
                "cand_p25_us": bench_res["cand_p25_us"],
                "cand_p50_us": bench_res["cand_p50_us"],
                "cand_p90_us": bench_res["cand_p90_us"],
                "speedup_p25": bench_res["speedup_p25"],
                "speedup_p50": bench_res["speedup_p50"],
                "speedup_p90": bench_res["speedup_p90"],
                "speedup_composite": bench_res["speedup_composite"],
                "cpu_burn_ratio": skew_res["cpu_burn_ratio"],
                "dead_peer_wall_s": peer_res["dead_peer_wall_s"],
                "hw_probe_drift": round(hw_drift, 4),
            }
            report["reward"] = final_reward
            float_reward.write_float_reward_atomic(
                reward_path,
                final_reward,
                also_write_json=True,
                rubric=rubric if final_reward > 0.0 else None,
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
