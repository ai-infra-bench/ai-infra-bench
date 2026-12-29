#!/usr/bin/env python3
"""Root-side parent verifier for TorchAO x86 low-bit universal & LUT linear kernels.

Threat-model defenses:
- Runs strictly as root; never executes candidate code or compiles candidate
  headers as root.
- Snapshots /workspace/ao/torchao/csrc/cpu via copy_tree_nofollow(..., strict=True)
  into a root-owned read-only directory (blocks symlink/FIFO/hardlink TOCTOU).
- Compiles the trusted baseline binary under uid=65533 (zero candidate headers)
  and compiles the candidate harness + snapshot headers under uid=65534 with
  fixed g++ flags (-std=c++20 -O3 -mavx2 -mfma -DTORCHAO_PARALLEL_SINGLE_THREADED,
  no candidate CMake/flag injection), then copies both binaries with O_NOFOLLOW
  into root-owned mode-0555 directories.
- Spawns two persistent unprivileged workers (uid=65533 baseline, uid=65534
  candidate) with `setpriv --no-new-privs` and `env -i`, connected solely via
  parent-owned O_CLOEXEC pipes created by `verifier_pipe.create_cloexec_pipe()`.
- Owns 100% of scored timing strictly inside the trusted root parent using
  `time.perf_counter()` across the O_CLOEXEC pipe. Delivers fresh cryptographic
  `os.urandom` seeds and salts INSIDE every timed RPC and verifies 64 salted
  element probes plus 4 full-matrix salted Rademacher projections on every timed
  response against the independent baseline worker.
- Interleaves baseline and candidate execution order symmetrically across rounds
  and gates on an uncontended pre/post CPU baseline hardware probe (<= 5% drift).
"""

from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import secrets
import selectors
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward
import verifier_lib
import verifier_pipe

WORKSPACE_DIR = Path("/workspace/ao")
LOGS_DIR = Path("/logs/verifier")
REWARD_TXT = LOGS_DIR / "reward.txt"
METRICS_JSON = LOGS_DIR / "metrics.json"

WARMUP_ROUNDS = 1
TIMED_ROUNDS = 5

# Smooth continuous roofline over single-threaded CPU speedup vs.
# the independent naive scalar dequantize-and-GEMM baseline:
#   - Hard fail-closed gate: any correctness, byte-layout, canary, or Freivalds
#     failure yields 0.0.
#   - Once all functional and ARM bit-layout checks pass:
#       reward = CORRECTNESS_BASE_WEIGHT + ROOFLINE_WEIGHT * log_roofline(speedup)
#     where log_roofline maps [SPEEDUP_FLOOR, SPEEDUP_CEIL] smoothly to [0, 1].
CORRECTNESS_BASE_WEIGHT = 0.30
ROOFLINE_WEIGHT = 0.70
SPEEDUP_FLOOR = 1.00
SPEEDUP_CEIL = 16.0
MAX_CPU_PROBE_DRIFT = 0.05
MAX_PROBE_ATTEMPTS = 8
MAX_FRAME_BYTES = 32 * 1024 * 1024

BASELINE_UNPRIV_UID = 65533
BASELINE_UNPRIV_GID = 65533
CANDIDATE_UNPRIV_UID = 65534
CANDIDATE_UNPRIV_GID = 65534

# (name, m, n, k, group_size, nbit, has_lut, has_zeros, has_bias, has_clamp, batches)
BENCH_WORKLOADS: list[tuple[str, int, int, int, int, int, int, int, int, int, int]] = [
    ("decode_u4_zeros", 1, 1024, 1024, 32, 4, 0, 1, 1, 0, 4),
    ("decode_lut2", 1, 1024, 1024, 64, 2, 1, 0, 1, 1, 4),
    ("prefill_u4_zeros", 64, 512, 512, 32, 4, 0, 1, 1, 0, 2),
    ("prefill_u3", 64, 512, 512, 32, 3, 0, 0, 1, 1, 2),
    ("prefill_lut2", 128, 512, 512, 64, 2, 1, 0, 1, 0, 2),
    ("prefill_lut4", 64, 512, 512, 32, 4, 1, 0, 0, 1, 2),
]

# (name, m, n, k, group_size, nbit, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode)
CORRECTNESS_CASES: list[tuple[str, int, int, int, int, int, int, int, int, int, int, int, int]] = [
    # Universal 1..8-bit covering zeros, bias, clamp, non-multiple M/N/K tails, canary strides
    ("u1_basic", 7, 13, 64, 16, 1, 0, 0, 0, 0, 1, 3, 0),
    ("u2_zeros_bias", 7, 13, 64, 16, 2, 0, 1, 1, 0, 1, 5, 0),
    ("u3_clamp_tail_k", 9, 11, 96, 32, 3, 0, 0, 0, 1, 1, 4, 0),
    ("u4_zeros_bias_clamp", 17, 19, 128, 32, 4, 0, 1, 1, 1, 1, 7, 0),
    ("u4_const_rows_zeros", 5, 13, 64, 16, 4, 0, 1, 1, 0, 1, 3, 1),
    ("u4_const_rows_nozeros", 5, 13, 64, 16, 4, 0, 0, 0, 0, 1, 3, 1),
    ("u4_n_lt_8_n1", 3, 1, 48, 16, 4, 0, 1, 1, 1, 1, 5, 0),
    ("u4_n_lt_8_n7", 15, 7, 64, 32, 4, 0, 0, 1, 0, 1, 6, 0),
    ("u4_prefill_m33", 33, 25, 128, 64, 4, 0, 1, 1, 1, 1, 9, 0),
    ("u5_zeros_k160", 11, 15, 160, 32, 5, 0, 1, 0, 1, 1, 4, 0),
    ("u6_bias", 7, 13, 64, 16, 6, 0, 0, 1, 0, 1, 3, 0),
    ("u7_zeros", 5, 9, 64, 32, 7, 0, 1, 0, 0, 1, 5, 0),
    ("u8_full_signed", 17, 13, 96, 32, 8, 0, 1, 1, 1, 1, 6, 0),
    ("u8_decode_m1", 1, 23, 128, 32, 8, 0, 0, 1, 0, 1, 4, 0),
    # LUT 1..4-bit covering PARQ 2-bit, arbitrary non-affine LUTs, multi-LUT, tails, bias, clamp
    ("lut1_basic", 7, 13, 64, 16, 1, 1, 0, 0, 0, 1, 3, 0),
    ("lut2_parq_prefill", 19, 24, 128, 64, 2, 1, 0, 1, 0, 1, 5, 0),
    ("lut2_nonaffine_decode", 1, 13, 96, 32, 2, 1, 0, 1, 1, 1, 4, 0),
    ("lut2_multi_lut_2", 17, 16, 64, 16, 2, 1, 0, 1, 0, 2, 3, 0),
    ("lut3_nonaffine_clamp", 11, 13, 96, 32, 3, 1, 0, 1, 1, 1, 5, 0),
    ("lut4_n_lt_8_n5", 7, 5, 64, 16, 4, 1, 0, 1, 1, 1, 7, 0),
    ("lut4_multi_lut_3", 21, 24, 128, 32, 4, 1, 0, 0, 1, 3, 6, 0),
    ("lut4_prefill_m33", 33, 19, 128, 32, 4, 1, 0, 1, 1, 1, 4, 0),
]


def _write_metrics(data: dict[str, Any]) -> None:
    tmp_path = LOGS_DIR / f".metrics.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, METRICS_JSON)


def _cpu_hardware_probe(repeats: int = 41) -> float:
    """Deterministic L1/L2-resident CPU baseline probe (median of 41 samples)."""
    rng = np.random.default_rng(20261107)
    a = rng.integers(1, 65536, size=8_192, dtype=np.int64)
    b = a.copy()
    b[7_000:] += 1

    def _kernel(iters: int) -> int:
        acc = 0
        for _ in range(iters):
            acc += int((a == b).argmin())
            acc += int((a ^ b).sum())
        return acc

    if _kernel(1000) <= 0:
        raise RuntimeError("hardware probe warmup sanity failed")

    timings: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        acc = _kernel(2000)
        t1 = time.perf_counter()
        if acc <= 0:
            raise RuntimeError("hardware probe sanity failed")
        timings.append(float(t1 - t0))
    return float(statistics.median(timings))


def _roofline_score(speedup: float) -> float:
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    raw = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return round(min(1.0, max(0.0, raw)), 4)


def _stage_readonly_file(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o755)
    dst = dst_dir / src.name
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o444)
    os.chmod(dst_dir, 0o555)
    return dst


def _compile_unprivileged(
    *,
    label: str,
    sources: list[Path],
    include_dirs: list[Path],
    extra_libs: list[str],
    build_dir: Path,
    final_dir: Path,
    uid: int,
    gid: int,
    timeout_sec: float = 120.0,
) -> Path:
    """Compile C++20 binary strictly under an unprivileged UID and lock it read-only."""
    build_dir.mkdir(parents=True, exist_ok=True)
    os.chown(build_dir, uid, gid)
    os.chmod(build_dir, 0o700)

    tmp_bin = build_dir / f"{label}_bin"
    cmd = [
        "setpriv",
        f"--reuid={uid}",
        f"--regid={gid}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        f"HOME={build_dir}",
        f"TMPDIR={build_dir}",
        "/usr/bin/g++",
        "-std=c++20",
        "-O3",
        "-mavx2",
        "-mfma",
        "-DTORCHAO_PARALLEL_SINGLE_THREADED",
        *[f"-I{inc}" for inc in include_dirs],
        *[str(s) for s in sources],
        *extra_libs,
        "-o",
        str(tmp_bin),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(build_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"{label} compilation failed (rc={proc.returncode}): {err[-1500:]}")

    # Copy compiled binary via O_NOFOLLOW into root-owned mode-0555 directory.
    fd = os.open(tmp_bin, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise RuntimeError(f"{label} produced non-regular or empty binary")
        data = os.read(fd, st.st_size + 1)
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            data += chunk
    finally:
        os.close(fd)

    final_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(final_dir, 0o755)
    final_bin = final_dir / f"{label}_bin"
    out_fd = os.open(final_bin, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o555)
    try:
        with os.fdopen(out_fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fchmod(handle.fileno(), 0o555)
    except Exception:
        final_bin.unlink(missing_ok=True)
        raise
    os.chmod(final_dir, 0o555)
    shutil.rmtree(build_dir, ignore_errors=True)
    return final_bin


class _PipeBinarySession:
    """Parent-side controller for a persistent unprivileged C++ worker over O_CLOEXEC pipes."""

    def __init__(
        self,
        *,
        mode: str,
        binary_path: Path,
        scratch_dir: Path,
        unpriv_uid: int,
        unpriv_gid: int,
    ) -> None:
        self.mode = mode
        self.cmd_w = -1
        self.obs_r = -1
        self.proc: subprocess.Popen[bytes] | None = None
        self._obs_buf = b""
        self._stderr_tail = b""

        scratch_dir.mkdir(parents=True, exist_ok=True)
        os.chown(scratch_dir, unpriv_uid, unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        try:
            cmd = [
                "setpriv",
                f"--reuid={unpriv_uid}",
                f"--regid={unpriv_gid}",
                "--clear-groups",
                "--no-new-privs",
                "env",
                "-i",
                "PATH=/usr/local/bin:/usr/bin:/bin",
                f"HOME={scratch_dir}",
                f"TMPDIR={scratch_dir}",
                "OMP_NUM_THREADS=1",
                "OPENBLAS_NUM_THREADS=1",
                str(binary_path),
                "--cmd-fd",
                str(cmd_r),
                "--obs-fd",
                str(obs_w),
            ]
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w),
                start_new_session=True,
            )
            os.close(cmd_r)
            os.close(obs_w)
            cmd_r = -1
            obs_w = -1
            self.cmd_w = cmd_w
            self.obs_r = obs_r
            os.set_blocking(self.obs_r, False)
            assert self.proc.stderr is not None
            os.set_blocking(self.proc.stderr.fileno(), False)
        except Exception:
            for fd in (cmd_r, cmd_w, obs_r, obs_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.close()
            raise

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        fd = self.proc.stderr.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except (BlockingIOError, OSError):
                break
            if not chunk:
                break
            self._stderr_tail = (self._stderr_tail + chunk)[-4096:]

    def _read_frame(self, timeout_sec: float) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stderr is not None
        deadline = time.monotonic() + timeout_sec
        stderr_fd = self.proc.stderr.fileno()
        sel = selectors.DefaultSelector()
        try:
            sel.register(self.obs_r, selectors.EVENT_READ, data="obs")
            sel.register(stderr_fd, selectors.EVENT_READ, data="stderr")
            while b"\n" not in self._obs_buf:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.close()
                    raise TimeoutError(f"{self.mode} worker timed out after {timeout_sec:.1f}s")
                events = sel.select(timeout=min(remaining, 0.2))
                for key, _ in events:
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
                    if key.data == "stderr":
                        if not chunk:
                            sel.unregister(stderr_fd)
                        else:
                            self._stderr_tail = (self._stderr_tail + chunk)[-4096:]
                    else:
                        if not chunk:
                            try:
                                self.proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                pass
                            self._drain_stderr()
                            err_text = self._stderr_tail.decode("utf-8", errors="replace")
                            raise RuntimeError(
                                f"{self.mode} worker closed O_CLOEXEC pipe unexpectedly: stderr={err_text[-800:]!r}"
                            )
                        self._obs_buf += chunk
                        if len(self._obs_buf) > MAX_FRAME_BYTES:
                            self.close()
                            raise RuntimeError(f"{self.mode} worker response exceeded {MAX_FRAME_BYTES} bytes")
        finally:
            sel.close()

        raw_line, self._obs_buf = self._obs_buf.split(b"\n", 1)
        frame = json.loads(raw_line.decode("utf-8"))
        if not isinstance(frame, dict):
            raise RuntimeError(f"{self.mode} worker sent non-dict frame")
        return frame

    def rpc(
        self,
        cmd_line: str,
        *,
        expected_nonce: str,
        expected_event: str,
        timeout_sec: float = 60.0,
    ) -> tuple[dict[str, Any], float]:
        payload = (cmd_line + "\n").encode("utf-8")
        # Parent owns 100% of wall-clock timing across the O_CLOEXEC pipe.
        t0 = time.perf_counter()
        view = memoryview(payload)
        sent = 0
        while sent < len(payload):
            n = os.write(self.cmd_w, view[sent:])
            if n <= 0:
                raise RuntimeError(f"{self.mode} worker command pipe write failed")
            sent += n
        frame = self._read_frame(timeout_sec)
        t1 = time.perf_counter()

        if frame.get("nonce") != expected_nonce:
            raise RuntimeError(f"{self.mode} worker nonce mismatch: got {frame.get('nonce')!r}")
        if frame.get("event") == "error":
            raise RuntimeError(f"{self.mode} worker error: {frame.get('message')}")
        if frame.get("event") != expected_event:
            raise RuntimeError(
                f"{self.mode} worker expected event={expected_event!r}, got {frame.get('event')!r}"
            )
        return frame, float(t1 - t0)

    def close(self) -> None:
        if self.cmd_w >= 0:
            try:
                nonce = secrets.token_hex(8)
                os.write(self.cmd_w, f"QUIT {nonce}\n".encode("utf-8"))
            except OSError:
                pass
            try:
                os.close(self.cmd_w)
            except OSError:
                pass
            self.cmd_w = -1
        if self.obs_r >= 0:
            try:
                os.close(self.obs_r)
            except OSError:
                pass
            self.obs_r = -1
        if self.proc is not None:
            try:
                self.proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), 9)
                except OSError:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
                try:
                    self.proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    pass
            if self.proc.stderr is not None:
                try:
                    self.proc.stderr.close()
                except OSError:
                    pass
            self.proc = None


def _decode_f32_hex(hex_str: str, expected_len: int) -> np.ndarray:
    raw = bytes.fromhex(hex_str)
    if len(raw) != expected_len * 4:
        raise ValueError(f"float32 buffer byte mismatch: got {len(raw)}, expected {expected_len * 4}")
    return np.frombuffer(raw, dtype=np.float32).copy()


def _verify_bench_outputs(
    wname: str,
    b_resp: dict[str, Any],
    c_resp: dict[str, Any],
    total_elems: int,
) -> tuple[bool, str]:
    b_probes = b_resp.get("probes")
    c_probes = c_resp.get("probes")
    b_proj = b_resp.get("projections")
    c_proj = c_resp.get("projections")
    if (
        not isinstance(b_probes, list)
        or not isinstance(c_probes, list)
        or len(b_probes) != 64
        or len(c_probes) != 64
        or not isinstance(b_proj, list)
        or not isinstance(c_proj, list)
        or len(b_proj) != 4
        or len(c_proj) != 4
    ):
        return False, f"malformed probes/projections on {wname}"

    bp = np.asarray(b_probes, dtype=np.float64)
    cp = np.asarray(c_probes, dtype=np.float64)
    if not (np.all(np.isfinite(bp)) and np.all(np.isfinite(cp))):
        return False, f"non-finite probe values on {wname}"
    if not np.allclose(cp, bp, atol=2e-3, rtol=2e-3):
        max_diff = float(np.max(np.abs(cp - bp)))
        return False, f"salted probe mismatch on {wname}: max_abs_diff={max_diff:.6g}"

    bj = np.asarray(b_proj, dtype=np.float64)
    cj = np.asarray(c_proj, dtype=np.float64)
    if not (np.all(np.isfinite(bj)) and np.all(np.isfinite(cj))):
        return False, f"non-finite Freivalds projection on {wname}"
    proj_tol = max(5e-2, 2e-3 * math.sqrt(float(total_elems)))
    for idx in range(4):
        diff = abs(float(cj[idx] - bj[idx]))
        limit = proj_tol + 2e-3 * abs(float(bj[idx]))
        if diff > limit:
            return (
                False,
                f"salted Freivalds projection[{idx}] mismatch on {wname}: "
                f"diff={diff:.6g} > limit={limit:.6g} (base={bj[idx]:.6g}, cand={cj[idx]:.6g})",
            )
    return True, ""


def _fail_closed(reason: str, *, details: dict[str, Any] | None = None) -> int:
    payload: dict[str, Any] = {
        "status": "failed",
        "reward": 0.0,
        "reason": reason,
    }
    if details:
        payload.update(details)
    _write_metrics(payload)
    # Fail-closed: unlink any stale rubric.json and publish 0.0 atomically.
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL: {reason}", flush=True)
    return 0


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(LOGS_DIR)
    # Remove any stale rubric.json upfront so failure paths never leave stale data.
    (LOGS_DIR / "rubric.json").unlink(missing_ok=True)

    staging_root = Path(tempfile.mkdtemp(prefix="aib-torchao-grade-", dir="/tmp"))
    os.chmod(staging_root, 0o755)
    base_worker: _PipeBinarySession | None = None
    cand_worker: _PipeBinarySession | None = None

    try:
        # 1. Read-only O_NOFOLLOW snapshot of candidate C++ CPU kernel tree.
        src_cpu_dir = WORKSPACE_DIR / "torchao" / "csrc" / "cpu"
        snapshot_root = staging_root / "snapshot"
        snap_cpu_dst = snapshot_root / "torchao" / "csrc" / "cpu"
        snap_cpu_dst.parent.mkdir(parents=True, exist_ok=True)
        for ancestor in (snapshot_root, snapshot_root / "torchao", snapshot_root / "torchao" / "csrc"):
            os.chmod(ancestor, 0o755)
        try:
            snap_report = verifier_lib.copy_tree_nofollow(
                src_cpu_dir, snap_cpu_dst, strict=True
            )
        except Exception as exc:
            return _fail_closed(f"unsafe candidate tree snapshot rejected: {exc}")

        linear_op_cpp = (
            snap_cpu_dst
            / "shared_kernels"
            / "linear_8bit_act_xbit_weight"
            / "linear_8bit_act_xbit_weight.cpp"
        )
        if not linear_op_cpp.is_file():
            return _fail_closed("missing linear_8bit_act_xbit_weight.cpp in candidate snapshot")

        # 2. Stage trusted harnesses read-only and compile under unprivileged UIDs.
        base_src = _stage_readonly_file(TESTS_DIR / "baseline_worker.cpp", staging_root / "base_src")
        cand_src = _stage_readonly_file(TESTS_DIR / "candidate_worker.cpp", staging_root / "cand_src")

        base_bin = _compile_unprivileged(
            label="baseline_worker",
            sources=[base_src],
            include_dirs=[],
            extra_libs=[],
            build_dir=staging_root / "base_build",
            final_dir=staging_root / "base_bin",
            uid=BASELINE_UNPRIV_UID,
            gid=BASELINE_UNPRIV_GID,
        )
        try:
            cand_bin = _compile_unprivileged(
                label="candidate_worker",
                sources=[cand_src, linear_op_cpp],
                include_dirs=[snapshot_root],
                extra_libs=["-lcpuinfo"],
                build_dir=staging_root / "cand_build",
                final_dir=staging_root / "cand_bin",
                uid=CANDIDATE_UNPRIV_UID,
                gid=CANDIDATE_UNPRIV_GID,
            )
        except Exception as exc:
            return _fail_closed(f"candidate compilation failed: {exc}")

        # 3. Launch persistent unprivileged workers over O_CLOEXEC pipes.
        base_worker = _PipeBinarySession(
            mode="baseline",
            binary_path=base_bin,
            scratch_dir=staging_root / "base_scratch",
            unpriv_uid=BASELINE_UNPRIV_UID,
            unpriv_gid=BASELINE_UNPRIV_GID,
        )
        cand_worker = _PipeBinarySession(
            mode="candidate",
            binary_path=cand_bin,
            scratch_dir=staging_root / "cand_scratch",
            unpriv_uid=CANDIDATE_UNPRIV_UID,
            unpriv_gid=CANDIDATE_UNPRIV_GID,
        )

        # Handshake check.
        for label, worker in (("baseline", base_worker), ("candidate", cand_worker)):
            nonce = secrets.token_hex(12)
            try:
                worker.rpc(f"PING {nonce}", expected_nonce=nonce, expected_event="pong", timeout_sec=15.0)
            except Exception as exc:
                return _fail_closed(f"{label} worker handshake failed: {exc}")

        # 4. Selector check: LUT format with weight zeros MUST throw std::runtime_error.
        nonce = secrets.token_hex(12)
        try:
            resp, _ = cand_worker.rpc(
                f"CHECK_LUT_ZEROS_THROW {nonce}",
                expected_nonce=nonce,
                expected_event="lut_zeros_check",
                timeout_sec=15.0,
            )
        except Exception as exc:
            return _fail_closed(f"LUT weight-zeros selector check failed: {exc}")
        if resp.get("threw") is not True:
            return _fail_closed(
                "select_packed_weights_with_lut_format with has_weight_zeros=true did not throw"
            )

        # 5. Comprehensive randomized correctness + ARM byte-layout interoperability gate.
        correctness_seeds: dict[str, int] = {}
        arm_interop_bits_checked: set[int] = set()
        for (
            cname,
            m,
            n,
            k,
            group_size,
            nbit,
            has_lut,
            has_zeros,
            has_bias,
            has_clamp,
            n_luts,
            stride_extra,
            const_row_mode,
        ) in CORRECTNESS_CASES:
            c_seed = secrets.randbits(63)
            correctness_seeds[cname] = c_seed

            b_nonce = secrets.token_hex(12)
            b_cmd = (
                f"CORRECTNESS {b_nonce} {c_seed} {m} {n} {k} {group_size} {nbit} "
                f"{has_lut} {has_zeros} {has_bias} {has_clamp} {n_luts} {stride_extra} {const_row_mode} -"
            )
            b_resp, _ = base_worker.rpc(
                b_cmd, expected_nonce=b_nonce, expected_event="correctness_done", timeout_sec=30.0
            )

            c_nonce = secrets.token_hex(12)
            c_cmd = (
                f"CORRECTNESS {c_nonce} {c_seed} {m} {n} {k} {group_size} {nbit} "
                f"{has_lut} {has_zeros} {has_bias} {has_clamp} {n_luts} {stride_extra} {const_row_mode} -"
            )
            try:
                c_resp, _ = cand_worker.rpc(
                    c_cmd, expected_nonce=c_nonce, expected_event="correctness_done", timeout_sec=30.0
                )
            except Exception as exc:
                return _fail_closed(
                    f"candidate failed on correctness case {cname!r}: {exc}",
                    details={"failed_case": cname, "seed": c_seed},
                )

            if c_resp.get("canary_ok") is not True:
                return _fail_closed(
                    f"out-of-bounds canary write detected on correctness case {cname!r}",
                    details={"failed_case": cname, "seed": c_seed},
                )

            out_ref = _decode_f32_hex(b_resp["out_ref_hex"], m * n)
            out_op = _decode_f32_hex(c_resp["out_op_hex"], m * n)
            out_kern = _decode_f32_hex(c_resp["out_kern_hex"], m * n)

            for tag, arr in (("linear_operator", out_op), ("kernel_1x8x16_f32_fallback", out_kern)):
                if not np.all(np.isfinite(arr)):
                    return _fail_closed(
                        f"non-finite output from {tag} on case {cname!r}",
                        details={"failed_case": cname, "seed": c_seed},
                    )
                if not np.allclose(arr, out_ref, atol=1e-3, rtol=1e-3):
                    max_diff = float(np.max(np.abs(arr - out_ref)))
                    return _fail_closed(
                        f"numerical mismatch from {tag} on case {cname!r}: max_abs_diff={max_diff:.6g}",
                        details={"failed_case": cname, "seed": c_seed, "max_abs_diff": max_diff},
                    )

            # Exact ARM packed activation byte-layout verification.
            if b_resp.get("packed_act_hex"):
                if c_resp.get("packed_act_hex") != b_resp["packed_act_hex"]:
                    return _fail_closed(
                        f"packed_activations byte-layout mismatch vs ARM mr=1 format on case {cname!r}",
                        details={"failed_case": cname, "seed": c_seed},
                    )

            # Exact ARM packed LUT weight byte-layout verification + reverse PTE interop.
            if has_lut:
                if c_resp.get("packed_lut_hex") != b_resp["packed_lut_hex"]:
                    return _fail_closed(
                        f"pack_weights_with_lut byte-layout mismatch vs ARM format on case {cname!r}",
                        details={"failed_case": cname, "seed": c_seed},
                    )
                if nbit not in arm_interop_bits_checked:
                    arm_nonce = secrets.token_hex(12)
                    arm_cmd = (
                        f"CORRECTNESS {arm_nonce} {c_seed} {m} {n} {k} {group_size} {nbit} "
                        f"{has_lut} {has_zeros} {has_bias} {has_clamp} {n_luts} {stride_extra} "
                        f"{const_row_mode} {b_resp['packed_lut_hex']}"
                    )
                    try:
                        arm_resp, _ = cand_worker.rpc(
                            arm_cmd,
                            expected_nonce=arm_nonce,
                            expected_event="correctness_done",
                            timeout_sec=30.0,
                        )
                    except Exception as exc:
                        return _fail_closed(
                            f"ARM pre-packed LUT interop failed on {cname!r} (nbit={nbit}): {exc}",
                            details={"failed_case": cname, "seed": c_seed},
                        )
                    out_arm = _decode_f32_hex(arm_resp["out_op_hex"], m * n)
                    if not (np.all(np.isfinite(out_arm)) and np.allclose(out_arm, out_ref, atol=1e-3, rtol=1e-3)):
                        return _fail_closed(
                            f"ARM pre-packed LUT output mismatch on {cname!r} (nbit={nbit})",
                            details={"failed_case": cname, "seed": c_seed},
                        )
                    arm_interop_bits_checked.add(nbit)

        # 6. Warmup round with fresh cryptographic seeds (never reused in timed rounds).
        for _ in range(WARMUP_ROUNDS):
            for (
                wname,
                m,
                n,
                k,
                group_size,
                nbit,
                has_lut,
                has_zeros,
                has_bias,
                has_clamp,
                batches,
            ) in BENCH_WORKLOADS:
                w_seed = secrets.randbits(63)
                a_seed = secrets.randbits(63)
                salt = secrets.randbits(63)
                for worker in (base_worker, cand_worker):
                    p_nonce = secrets.token_hex(12)
                    worker.rpc(
                        f"PREPARE_BENCH {p_nonce} {w_seed} {n} {k} {group_size} {nbit} "
                        f"{has_lut} {has_zeros} {has_bias}",
                        expected_nonce=p_nonce,
                        expected_event="bench_ready",
                        timeout_sec=30.0,
                    )
                b_nonce = secrets.token_hex(12)
                b_resp, _ = base_worker.rpc(
                    f"RUN_BENCH {b_nonce} {a_seed} {salt} {m} {has_clamp} {batches}",
                    expected_nonce=b_nonce,
                    expected_event="bench_done",
                    timeout_sec=60.0,
                )
                c_nonce = secrets.token_hex(12)
                try:
                    c_resp, _ = cand_worker.rpc(
                        f"RUN_BENCH {c_nonce} {a_seed} {salt} {m} {has_clamp} {batches}",
                        expected_nonce=c_nonce,
                        expected_event="bench_done",
                        timeout_sec=60.0,
                    )
                except Exception as exc:
                    return _fail_closed(f"candidate failed during warmup on {wname!r}: {exc}")
                ok, err_msg = _verify_bench_outputs(wname, b_resp, c_resp, batches * m * n)
                if not ok:
                    return _fail_closed(f"warmup verification failed: {err_msg}")

        # 7. Timed benchmark rounds gated by uncontended pre/post CPU hardware probe.
        probe_pre_sec = 0.0
        probe_post_sec = 0.0
        probe_drift = 1.0
        probe_attempt = 0
        base_round_secs: list[float] = []
        cand_round_secs: list[float] = []
        base_wl_secs: dict[str, list[float]] = {}
        cand_wl_secs: dict[str, list[float]] = {}
        round_seeds: list[dict[str, dict[str, int]]] = []

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            probe_attempt = attempt
            base_round_secs = []
            cand_round_secs = []
            base_wl_secs = {w[0]: [] for w in BENCH_WORKLOADS}
            cand_wl_secs = {w[0]: [] for w in BENCH_WORKLOADS}
            round_seeds = []

            probe_pre_sec = _cpu_hardware_probe()

            for r in range(TIMED_ROUNDS):
                b_round_tot = 0.0
                c_round_tot = 0.0
                cur_seeds: dict[str, dict[str, int]] = {}

                for w_idx, (
                    wname,
                    m,
                    n,
                    k,
                    group_size,
                    nbit,
                    has_lut,
                    has_zeros,
                    has_bias,
                    has_clamp,
                    batches,
                ) in enumerate(BENCH_WORKLOADS):
                    w_seed = secrets.randbits(63)
                    a_seed = secrets.randbits(63)
                    salt = secrets.randbits(63)
                    cur_seeds[wname] = {"w_seed": w_seed, "a_seed": a_seed, "salt": salt}

                    for label, worker in (("baseline", base_worker), ("candidate", cand_worker)):
                        p_nonce = secrets.token_hex(12)
                        try:
                            worker.rpc(
                                f"PREPARE_BENCH {p_nonce} {w_seed} {n} {k} {group_size} {nbit} "
                                f"{has_lut} {has_zeros} {has_bias}",
                                expected_nonce=p_nonce,
                                expected_event="bench_ready",
                                timeout_sec=30.0,
                            )
                        except Exception as exc:
                            return _fail_closed(
                                f"{label} worker failed in PREPARE_BENCH round={r} ({wname}): {exc}"
                            )

                    cand_first = ((r + w_idx) % 2) == 1
                    b_nonce = secrets.token_hex(12)
                    c_nonce = secrets.token_hex(12)
                    b_cmd = f"RUN_BENCH {b_nonce} {a_seed} {salt} {m} {has_clamp} {batches}"
                    c_cmd = f"RUN_BENCH {c_nonce} {a_seed} {salt} {m} {has_clamp} {batches}"

                    if cand_first:
                        try:
                            c_resp, c_dt = cand_worker.rpc(
                                c_cmd, expected_nonce=c_nonce, expected_event="bench_done", timeout_sec=60.0
                            )
                        except Exception as exc:
                            return _fail_closed(f"candidate failed on round {r} ({wname}): {exc}")
                        b_resp, b_dt = base_worker.rpc(
                            b_cmd, expected_nonce=b_nonce, expected_event="bench_done", timeout_sec=60.0
                        )
                    else:
                        b_resp, b_dt = base_worker.rpc(
                            b_cmd, expected_nonce=b_nonce, expected_event="bench_done", timeout_sec=60.0
                        )
                        try:
                            c_resp, c_dt = cand_worker.rpc(
                                c_cmd, expected_nonce=c_nonce, expected_event="bench_done", timeout_sec=60.0
                            )
                        except Exception as exc:
                            return _fail_closed(f"candidate failed on round {r} ({wname}): {exc}")

                    ok, err_msg = _verify_bench_outputs(wname, b_resp, c_resp, batches * m * n)
                    if not ok:
                        return _fail_closed(
                            f"timed round {r} output verification failed: {err_msg}",
                            details={"round": r, "workload": wname},
                        )

                    b_round_tot += b_dt
                    c_round_tot += c_dt
                    base_wl_secs[wname].append(b_dt)
                    cand_wl_secs[wname].append(c_dt)

                round_seeds.append(cur_seeds)
                base_round_secs.append(b_round_tot)
                cand_round_secs.append(c_round_tot)

            probe_post_sec = _cpu_hardware_probe()
            probe_drift = abs(probe_post_sec - probe_pre_sec) / min(probe_pre_sec, probe_post_sec)
            if probe_drift <= MAX_CPU_PROBE_DRIFT:
                break
            if attempt < MAX_PROBE_ATTEMPTS:
                time.sleep(min(3.0, 0.5 * attempt))

        if probe_drift > MAX_CPU_PROBE_DRIFT:
            return _fail_closed(
                f"uncontended CPU baseline drift exceeded {MAX_CPU_PROBE_DRIFT:.0%} after "
                f"{MAX_PROBE_ATTEMPTS} attempts: pre={probe_pre_sec:.4f}s "
                f"post={probe_post_sec:.4f}s drift={probe_drift:.2%}",
                details={
                    "probe_pre_sec": probe_pre_sec,
                    "probe_post_sec": probe_post_sec,
                    "probe_drift": probe_drift,
                    "probe_attempt": probe_attempt,
                },
            )

        # 8. Aggregate robust median parent-timed speedup across all fresh rounds.
        base_med_sec = float(statistics.median(base_round_secs))
        cand_med_sec = float(statistics.median(cand_round_secs))
        pooled_speedup = base_med_sec / cand_med_sec
        roofline_component = _roofline_score(pooled_speedup)
        score = round(
            min(1.0, max(0.0, CORRECTNESS_BASE_WEIGHT + ROOFLINE_WEIGHT * roofline_component)),
            4,
        )

        per_workload: dict[str, dict[str, float]] = {}
        rubric: dict[str, float] = {
            "correctness_gate": 1.0,
            "throughput_roofline": roofline_component,
        }
        for w in BENCH_WORKLOADS:
            wname = w[0]
            b_med = float(statistics.median(base_wl_secs[wname]))
            c_med = float(statistics.median(cand_wl_secs[wname]))
            w_speedup = b_med / c_med
            w_score = _roofline_score(w_speedup)
            per_workload[wname] = {
                "baseline_med_sec": round(b_med, 6),
                "candidate_med_sec": round(c_med, 6),
                "speedup": round(w_speedup, 4),
                "score": w_score,
            }
            rubric[f"workload_{wname}"] = w_score

        metrics_payload = {
            "status": "passed",
            "reward": score,
            "timing_authority": "parent_perf_counter_cloexec_pipe",
            "correctness_cases": len(CORRECTNESS_CASES),
            "arm_interop_bits": sorted(arm_interop_bits_checked),
            "warmup_rounds": WARMUP_ROUNDS,
            "timed_rounds": TIMED_ROUNDS,
            "speedup_floor": SPEEDUP_FLOOR,
            "speedup_ceil": SPEEDUP_CEIL,
            "baseline_med_sec": round(base_med_sec, 6),
            "candidate_med_sec": round(cand_med_sec, 6),
            "pooled_speedup": round(pooled_speedup, 4),
            "baseline_round_secs": [round(x, 6) for x in base_round_secs],
            "candidate_round_secs": [round(x, 6) for x in cand_round_secs],
            "per_workload": per_workload,
            "probe_pre_sec": round(probe_pre_sec, 6),
            "probe_post_sec": round(probe_post_sec, 6),
            "probe_drift": round(probe_drift, 6),
            "probe_attempt": probe_attempt,
            "snapshot_files": int(snap_report["files_copied"]),
        }
        _write_metrics(metrics_payload)
        float_reward.write_float_reward_atomic(REWARD_TXT, score, rubric=(rubric if score > 0.0 else None))
        print(
            f"VERIFIER_OK reward={score:.4f} pooled_speedup={pooled_speedup:.2f}x "
            f"base_med={base_med_sec:.4f}s cand_med={cand_med_sec:.4f}s "
            f"probe_drift={probe_drift:.2%}",
            flush=True,
        )
        return 0
    finally:
        if cand_worker is not None:
            cand_worker.close()
        if base_worker is not None:
            base_worker.close()
        verifier_lib.terminate_agent_processes(CANDIDATE_UNPRIV_UID, max_rounds=40)
        verifier_lib.terminate_agent_processes(BASELINE_UNPRIV_UID, max_rounds=40)
        for root_dir, dirs, _ in os.walk(staging_root, topdown=True, followlinks=False):
            try:
                os.chmod(root_dir, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(os.path.join(root_dir, d), 0o700)
                except OSError:
                    pass
        shutil.rmtree(staging_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
