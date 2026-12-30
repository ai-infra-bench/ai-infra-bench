#!/usr/bin/env python3
"""Root-side parent verifier for TorchAO x86 low-bit universal & LUT linear kernels.

Threat-model defenses:
- Runs strictly as root; never executes candidate code or compiles candidate
  headers as root.
- Snapshots /workspace/ao/torchao/csrc/cpu via copy_tree_nofollow(..., strict=True)
  into a root-owned read-only directory (blocks symlink/FIFO/hardlink TOCTOU).
- Compiles candidate harness (`candidate_harness_main.cpp`) in a SEPARATE
  translation unit with ZERO candidate includes, linking via a narrow C ABI
  (`candidate_bridge.h`) to `candidate_adapter.cpp` + snapshot headers under
  uid=65534 with fixed flags (-std=c++20 -O3 -mavx2 -mfma
  -DTORCHAO_PARALLEL_SINGLE_THREADED). Baseline compiles with the exact same
  -std=c++20 -O3 -mavx2 -mfma flags under uid=65533 with zero workspace headers.
- Enforces single-core, single-threaded execution via:
    1) `taskset -c <pin_cpu>` + verified `os.sched_getaffinity(pid) == {pin_cpu}`,
    2) a trusted seccomp-bpf wrapper (`sandbox_exec`) denying `clone`, `clone3`,
       `fork`, `vfork`, and `sched_setaffinity` BEFORE `execv`,
    3) parent `/proc` assertions verifying UID process count == 1, `Threads == 1`,
       and `cpu_time <= wall_time * 1.15 + 0.02`.
- Complete phase separation: candidate and baseline workers NEVER coexist.
  Every baseline phase and every pinned CPU drift probe asserts ZERO live
  UID 65534 processes exist in `/proc`.
- Zero untimed weight preparation on candidate: trusted baseline packs fresh
  foreign ARM-layout weights per round/workload and streams raw packed bytes +
  fresh cryptographic `os.urandom` activation seeds and salts INSIDE the
  parent-timed `RUN_BENCH_FOREIGN` RPC (`time.perf_counter()` over O_CLOEXEC
  pipes). Each foreign packed weight matrix is executed exactly once.
- Verifies 64 salted element probes plus 4 full-matrix salted Rademacher
  projections on every timed response against the independent baseline worker.
- Zero-floor smooth continuous logarithmic roofline: 1.0x baseline maps
  strictly to 0.0; headroom preserved above AVX2 for AVX-512/VNNI.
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
import struct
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

# Pure zero-floor smooth continuous concave roofline over single-threaded speedup
# against the compiler-vectorizable (-O3 -mavx2 -mfma) 1-row-at-a-time baseline:
#   speedup <= SPEEDUP_FLOOR (1.0x) -> 0.0
#   speedup >= SPEEDUP_CEIL (20.0x) -> 1.0
#   score = (log(speedup / FLOOR) / log(CEIL / FLOOR)) ** ROOFLINE_EXPONENT
SPEEDUP_FLOOR = 1.00
SPEEDUP_CEIL = 20.0
ROOFLINE_EXPONENT = 0.33
MAX_CPU_PROBE_DRIFT = 0.08
MAX_PROBE_ATTEMPTS = 8
MAX_FRAME_BYTES = 32 * 1024 * 1024
CLOCK_TICKS_PER_SEC = float(os.sysconf("SC_CLK_TCK"))

BASELINE_UNPRIV_UID = 65533
BASELINE_UNPRIV_GID = 65533
CANDIDATE_UNPRIV_UID = 65534
CANDIDATE_UNPRIV_GID = 65534

# (name, m, n, k, group_size, nbit, has_lut, has_zeros, has_bias, has_clamp, n_weight_mats)
# Each foreign packed weight matrix is executed ONCE inside RUN_BENCH_FOREIGN.
BENCH_WORKLOADS: list[tuple[str, int, int, int, int, int, int, int, int, int, int]] = [
    ("decode_u4_zeros", 1, 512, 512, 32, 4, 0, 1, 1, 0, 1),
    ("decode_lut2", 1, 512, 512, 64, 2, 1, 0, 1, 1, 1),
    ("prefill_u4_zeros", 128, 512, 512, 32, 4, 0, 1, 1, 0, 1),
    ("prefill_u3_zeros", 128, 512, 512, 32, 3, 0, 1, 1, 1, 1),
    ("prefill_lut2", 128, 512, 512, 64, 2, 1, 0, 1, 0, 1),
    ("prefill_lut4", 128, 512, 512, 32, 4, 1, 0, 0, 1, 1),
]

# (name, m, n, k, group_size, nbit, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode)
CORRECTNESS_CASES: list[tuple[str, int, int, int, int, int, int, int, int, int, int, int, int]] = [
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


def _uid_live_pids(target_uid: int) -> set[int]:
    """Return all live (non-zombie) PIDs owned by target_uid in /proc."""
    live: set[int] = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            status_text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        owned = False
        is_zombie = False
        for line in status_text.splitlines():
            if line.startswith("Uid:"):
                uids = {int(v) for v in line.split()[1:]}
                if target_uid in uids:
                    owned = True
            elif line.startswith("State:"):
                if "\tZ" in line or " Z " in line:
                    is_zombie = True
        if owned and not is_zombie:
            live.add(pid)
    return live


def _assert_zero_uid_processes(target_uid: int, context: str) -> None:
    pids = _uid_live_pids(target_uid)
    if pids:
        verifier_lib.terminate_agent_processes(target_uid, max_rounds=40)
        pids = _uid_live_pids(target_uid)
    if pids:
        raise RuntimeError(f"residual uid={target_uid} processes active during {context}: {sorted(pids)}")


def _proc_thread_count(pid: int) -> int:
    text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("Threads:"):
            return int(line.split()[1])
    raise RuntimeError(f"missing Threads field in /proc/{pid}/status")


def _proc_cpu_seconds(pid: int) -> float:
    text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    fields = text[text.rfind(")") + 2 :].split()
    # fields[11]=utime, [12]=stime, [13]=cutime, [14]=cstime
    ticks = int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
    return float(ticks) / CLOCK_TICKS_PER_SEC


def _cpu_hardware_probe(pin_cpu: int, repeats: int = 31) -> float:
    """Deterministic L1/L2-resident CPU baseline probe pinned to pin_cpu."""
    _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, "cpu_hardware_probe")
    _assert_zero_uid_processes(BASELINE_UNPRIV_UID, "cpu_hardware_probe")
    prev_aff = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {pin_cpu})
    try:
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
    finally:
        os.sched_setaffinity(0, prev_aff)


def _roofline_score(speedup: float) -> float:
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    frac = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return round(min(1.0, max(0.0, math.pow(max(0.0, frac), ROOFLINE_EXPONENT))), 4)


def _stage_readonly_files(src_files: list[Path], dst_dir: Path) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o755)
    out: list[Path] = []
    for src in src_files:
        dst = dst_dir / src.name
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
        out.append(dst)
    os.chmod(dst_dir, 0o555)
    return out


def _lock_binary_nofollow(src_bin: Path, final_dir: Path, name: str) -> Path:
    fd = os.open(src_bin, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise RuntimeError(f"{name} produced non-regular or empty binary")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)

    final_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(final_dir, 0o755)
    final_bin = final_dir / name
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
    return final_bin


def _run_unpriv_gxx(
    *,
    label: str,
    gxx_args: list[str],
    build_dir: Path,
    uid: int,
    gid: int,
    timeout_sec: float = 120.0,
) -> None:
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
        *gxx_args,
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


def _compile_single_unpriv(
    *,
    label: str,
    source: Path,
    build_dir: Path,
    final_dir: Path,
    uid: int,
    gid: int,
    extra_flags: list[str],
) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    os.chown(build_dir, uid, gid)
    os.chmod(build_dir, 0o700)
    tmp_bin = build_dir / f"{label}_bin"
    _run_unpriv_gxx(
        label=label,
        gxx_args=["-std=c++20", *extra_flags, str(source), "-o", str(tmp_bin)],
        build_dir=build_dir,
        uid=uid,
        gid=gid,
    )
    final_bin = _lock_binary_nofollow(tmp_bin, final_dir, f"{label}_bin")
    shutil.rmtree(build_dir, ignore_errors=True)
    return final_bin


def _compile_candidate_separate_tus(
    *,
    harness_main_src: Path,
    adapter_src: Path,
    bridge_inc_dir: Path,
    linear_op_cpp: Path,
    snapshot_root: Path,
    build_dir: Path,
    final_dir: Path,
) -> Path:
    """Compile trusted harness main and candidate adapter in SEPARATE TUs under uid=65534."""
    build_dir.mkdir(parents=True, exist_ok=True)
    os.chown(build_dir, CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID)
    os.chmod(build_dir, 0o700)

    common_flags = [
        "-std=c++20",
        "-O3",
        "-mavx2",
        "-mfma",
        "-DTORCHAO_PARALLEL_SINGLE_THREADED",
    ]
    main_obj = build_dir / "harness_main.o"
    adapter_obj = build_dir / "candidate_adapter.o"
    linear_obj = build_dir / "linear_op.o"
    tmp_bin = build_dir / "candidate_worker_bin"

    # 1) Trusted harness TU: ZERO -I<snapshot_root>, cannot see candidate headers or macros.
    _run_unpriv_gxx(
        label="candidate_harness_main",
        gxx_args=[*common_flags, f"-I{bridge_inc_dir}", "-c", str(harness_main_src), "-o", str(main_obj)],
        build_dir=build_dir,
        uid=CANDIDATE_UNPRIV_UID,
        gid=CANDIDATE_UNPRIV_GID,
    )
    # 2) Isolated adapter TU: includes candidate headers only behind extern "C" bridge.
    _run_unpriv_gxx(
        label="candidate_adapter",
        gxx_args=[
            *common_flags,
            f"-I{bridge_inc_dir}",
            f"-I{snapshot_root}",
            "-c",
            str(adapter_src),
            "-o",
            str(adapter_obj),
        ],
        build_dir=build_dir,
        uid=CANDIDATE_UNPRIV_UID,
        gid=CANDIDATE_UNPRIV_GID,
    )
    # 3) TorchAO linear_operator TU from read-only snapshot.
    _run_unpriv_gxx(
        label="linear_operator",
        gxx_args=[
            *common_flags,
            f"-I{snapshot_root}",
            "-c",
            str(linear_op_cpp),
            "-o",
            str(linear_obj),
        ],
        build_dir=build_dir,
        uid=CANDIDATE_UNPRIV_UID,
        gid=CANDIDATE_UNPRIV_GID,
    )
    # 4) Link unprivileged.
    _run_unpriv_gxx(
        label="candidate_link",
        gxx_args=[str(main_obj), str(adapter_obj), str(linear_obj), "-lcpuinfo", "-lpthread", "-o", str(tmp_bin)],
        build_dir=build_dir,
        uid=CANDIDATE_UNPRIV_UID,
        gid=CANDIDATE_UNPRIV_GID,
    )

    final_bin = _lock_binary_nofollow(tmp_bin, final_dir, "candidate_worker_bin")
    shutil.rmtree(build_dir, ignore_errors=True)
    return final_bin


class _PipeBinarySession:
    """Parent-side controller for a pinned, seccomp-sandboxed unprivileged C++ worker."""

    def __init__(
        self,
        *,
        mode: str,
        sandbox_bin: Path,
        binary_path: Path,
        scratch_dir: Path,
        unpriv_uid: int,
        unpriv_gid: int,
        pin_cpu: int,
    ) -> None:
        self.mode = mode
        self.unpriv_uid = unpriv_uid
        self.pin_cpu = pin_cpu
        self.cmd_w = -1
        self.obs_r = -1
        self.proc: subprocess.Popen[bytes] | None = None
        self._obs_buf = b""
        self._stderr_tail = b""

        shutil.rmtree(scratch_dir, ignore_errors=True)
        scratch_dir.mkdir(parents=True, exist_ok=True)
        os.chown(scratch_dir, unpriv_uid, unpriv_gid)
        os.chmod(scratch_dir, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        try:
            cmd = [
                "taskset",
                "-c",
                str(pin_cpu),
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
                str(sandbox_bin),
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
            os.set_blocking(self.cmd_w, False)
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

    def assert_single_thread_and_pinned(self) -> None:
        assert self.proc is not None
        pid = self.proc.pid
        live = _uid_live_pids(self.unpriv_uid)
        if live != {pid}:
            raise RuntimeError(
                f"{self.mode} uid={self.unpriv_uid} process isolation violated: live={sorted(live)}, expected={[pid]}"
            )
        threads = _proc_thread_count(pid)
        if threads != 1:
            raise RuntimeError(
                f"{self.mode} worker spawned extra threads: Threads={threads} (expected 1)"
            )
        aff = os.sched_getaffinity(pid)
        if aff != {self.pin_cpu}:
            raise RuntimeError(
                f"{self.mode} worker CPU affinity escaped: {sorted(aff)} (expected [{self.pin_cpu}])"
            )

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

    def _send_and_read_frame(
        self,
        payload: bytes,
        *,
        timeout_sec: float,
        trailing_bytes_key: str | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        assert self.proc is not None and self.proc.stderr is not None
        deadline = time.monotonic() + timeout_sec
        stderr_fd = self.proc.stderr.fileno()
        view = memoryview(payload)
        sent = 0
        total_send = len(payload)

        sel = selectors.DefaultSelector()
        try:
            sel.register(self.obs_r, selectors.EVENT_READ, data="obs")
            sel.register(stderr_fd, selectors.EVENT_READ, data="stderr")
            if total_send > 0:
                sel.register(self.cmd_w, selectors.EVENT_WRITE, data="cmd")

            # First phase: finish writing payload AND receive newline-terminated JSON header.
            while sent < total_send or b"\n" not in self._obs_buf:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.close()
                    raise TimeoutError(f"{self.mode} worker timed out after {timeout_sec:.1f}s")
                events = sel.select(timeout=min(remaining, 0.2))
                for key, _ in events:
                    fd = key.fileobj
                    assert isinstance(fd, int)
                    if key.data == "cmd":
                        try:
                            n = os.write(self.cmd_w, view[sent:])
                        except BlockingIOError:
                            continue
                        except OSError as exc:
                            if exc.errno in (errno.EAGAIN, errno.EINTR):
                                continue
                            self._drain_stderr()
                            err_text = self._stderr_tail.decode("utf-8", errors="replace")
                            raise RuntimeError(
                                f"{self.mode} worker pipe write failed ({exc}): stderr={err_text[-600:]!r}"
                            )
                        if n <= 0:
                            raise RuntimeError(f"{self.mode} worker pipe write returned 0")
                        sent += n
                        if sent >= total_send:
                            sel.unregister(self.cmd_w)
                    elif key.data == "stderr":
                        try:
                            chunk = os.read(stderr_fd, 65536)
                        except (BlockingIOError, OSError):
                            continue
                        if not chunk:
                            sel.unregister(stderr_fd)
                        else:
                            self._stderr_tail = (self._stderr_tail + chunk)[-4096:]
                    else:
                        try:
                            chunk = os.read(self.obs_r, 65536)
                        except BlockingIOError:
                            continue
                        except OSError as exc:
                            if exc.errno in (errno.EAGAIN, errno.EINTR):
                                continue
                            chunk = b""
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

            raw_line, self._obs_buf = self._obs_buf.split(b"\n", 1)
            frame = json.loads(raw_line.decode("utf-8"))
            if not isinstance(frame, dict):
                raise RuntimeError(f"{self.mode} worker sent non-dict frame")

            trailing = b""
            if trailing_bytes_key is not None and frame.get("event") != "error":
                need = int(frame.get(trailing_bytes_key, 0))
                while len(self._obs_buf) < need:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.close()
                        raise TimeoutError(f"{self.mode} worker timed out reading binary payload")
                    events = sel.select(timeout=min(remaining, 0.2))
                    for key, _ in events:
                        if key.data == "obs":
                            try:
                                chunk = os.read(self.obs_r, 65536)
                            except (BlockingIOError, OSError):
                                continue
                            if not chunk:
                                raise RuntimeError(f"{self.mode} worker EOF during binary payload")
                            self._obs_buf += chunk
                trailing = self._obs_buf[:need]
                self._obs_buf = self._obs_buf[need:]
        finally:
            sel.close()
        return frame, trailing

    def rpc(
        self,
        cmd_line: str,
        *,
        expected_nonce: str,
        expected_event: str,
        binary_payload: bytes = b"",
        trailing_bytes_key: str | None = None,
        timeout_sec: float = 60.0,
        enforce_cpu_ratio: bool = False,
    ) -> tuple[dict[str, Any], float, bytes]:
        assert self.proc is not None
        full_payload = (cmd_line + "\n").encode("utf-8") + binary_payload
        cpu_before = _proc_cpu_seconds(self.proc.pid) if enforce_cpu_ratio else 0.0
        t0 = time.perf_counter()
        frame, trailing = self._send_and_read_frame(
            full_payload, timeout_sec=timeout_sec, trailing_bytes_key=trailing_bytes_key
        )
        t1 = time.perf_counter()
        wall_dt = float(t1 - t0)

        if enforce_cpu_ratio:
            self.assert_single_thread_and_pinned()
            cpu_after = _proc_cpu_seconds(self.proc.pid)
            cpu_dt = max(0.0, cpu_after - cpu_before)
            if cpu_dt > wall_dt * 1.15 + 0.03:
                raise RuntimeError(
                    f"{self.mode} worker exceeded single-threaded CPU budget: "
                    f"cpu_dt={cpu_dt:.4f}s > 1.15 * wall_dt={wall_dt:.4f}s"
                )

        if frame.get("nonce") != expected_nonce:
            raise RuntimeError(f"{self.mode} worker nonce mismatch: got {frame.get('nonce')!r}")
        if frame.get("event") == "error":
            raise RuntimeError(f"{self.mode} worker error: {frame.get('message')}")
        if frame.get("event") != expected_event:
            raise RuntimeError(
                f"{self.mode} worker expected event={expected_event!r}, got {frame.get('event')!r}"
            )
        return frame, wall_dt, trailing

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
        verifier_lib.terminate_agent_processes(self.unpriv_uid, max_rounds=40)


def _decode_f32_hex(hex_str: str, expected_len: int) -> np.ndarray:
    raw = bytes.fromhex(hex_str)
    if len(raw) != expected_len * 4:
        raise ValueError(f"float32 buffer byte mismatch: got {len(raw)}, expected {expected_len * 4}")
    return np.frombuffer(raw, dtype=np.float32).copy()


def _verify_packed_activations_layout(
    cand_hex: str | None,
    base_hex: str,
    *,
    m: int,
    k: int,
    group_size: int,
    has_zeros: int,
    const_row_mode: int,
) -> bool:
    if not isinstance(cand_hex, str):
        return False
    if const_row_mode == 0:
        return cand_hex == base_hex
    try:
        cand = bytes.fromhex(cand_hex)
        base = bytes.fromhex(base_hex)
    except ValueError:
        return False
    row_sz = 4 + 1 + k + (4 * (k // group_size) if has_zeros else 0)
    if len(base) != m * row_sz or len(cand) != len(base):
        return False
    # In const_row_mode == 1, row 0 is all-zero (vmin == vmax == 0.0f). Upstream
    # ARM quantize asserts vmin < vmax, so any finite positive scale with every
    # qval[i] == zero_point and exact per-group int32 sums is a valid exact ARM
    # mr=1 encoding of the all-zero row. All other rows (including non-zero
    # constant rows +0.37f and -0.42f) must match byte-for-byte.
    if cand[row_sz:] != base[row_sz:]:
        return False
    row0 = cand[:row_sz]
    scale, zero_pt = struct.unpack_from("<fb", row0, 0)
    if not (math.isfinite(scale) and scale > 0.0):
        return False
    off = 5
    if has_zeros:
        for _ in range(k // group_size):
            qvals = struct.unpack_from(f"<{group_size}b", row0, off)
            off += group_size
            (gsum,) = struct.unpack_from("<i", row0, off)
            off += 4
            if any(q != zero_pt for q in qvals):
                return False
            if gsum != sum(qvals):
                return False
    else:
        qvals = struct.unpack_from(f"<{k}b", row0, off)
        off += k
        if any(q != zero_pt for q in qvals):
            return False
    return off == row_sz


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
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL: {reason}", flush=True)
    return 0


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(LOGS_DIR)
    (LOGS_DIR / "rubric.json").unlink(missing_ok=True)

    avail_cpus = sorted(os.sched_getaffinity(0))
    if not avail_cpus:
        raise RuntimeError("no available CPUs in affinity mask")
    pin_cpu = avail_cpus[-1]

    staging_root = Path(tempfile.mkdtemp(prefix="aib-torchao-grade-", dir="/tmp"))
    os.chmod(staging_root, 0o755)
    active_workers: list[_PipeBinarySession] = []

    def _spawn(mode: str, sandbox_bin: Path, bin_path: Path, uid: int, gid: int, tag: str) -> _PipeBinarySession:
        w = _PipeBinarySession(
            mode=mode,
            sandbox_bin=sandbox_bin,
            binary_path=bin_path,
            scratch_dir=staging_root / f"{mode}_scratch_{tag}",
            unpriv_uid=uid,
            unpriv_gid=gid,
            pin_cpu=pin_cpu,
        )
        active_workers.append(w)
        nonce = secrets.token_hex(12)
        w.rpc(f"PING {nonce}", expected_nonce=nonce, expected_event="pong", timeout_sec=15.0)
        w.assert_single_thread_and_pinned()
        return w

    def _close_and_reap(w: _PipeBinarySession) -> None:
        w.close()
        if w in active_workers:
            active_workers.remove(w)
        _assert_zero_uid_processes(w.unpriv_uid, f"post-{w.mode}-close")

    try:
        # 1. Read-only O_NOFOLLOW snapshot of candidate C++ CPU kernel tree.
        src_cpu_dir = WORKSPACE_DIR / "torchao" / "csrc" / "cpu"
        snapshot_root = staging_root / "snapshot"
        snap_cpu_dst = snapshot_root / "torchao" / "csrc" / "cpu"
        snap_cpu_dst.parent.mkdir(parents=True, exist_ok=True)
        for ancestor in (snapshot_root, snapshot_root / "torchao", snapshot_root / "torchao" / "csrc"):
            os.chmod(ancestor, 0o755)
        try:
            snap_report = verifier_lib.copy_tree_nofollow(src_cpu_dir, snap_cpu_dst, strict=True)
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

        # 2. Stage trusted sources read-only and compile under unprivileged UIDs.
        [sandbox_src] = _stage_readonly_files([TESTS_DIR / "sandbox_exec.cpp"], staging_root / "sandbox_src")
        [base_src] = _stage_readonly_files([TESTS_DIR / "baseline_worker.cpp"], staging_root / "base_src")
        cand_src_dir = staging_root / "cand_src"
        [bridge_hdr, main_src, adapter_src] = _stage_readonly_files(
            [
                TESTS_DIR / "candidate_bridge.h",
                TESTS_DIR / "candidate_harness_main.cpp",
                TESTS_DIR / "candidate_adapter.cpp",
            ],
            cand_src_dir,
        )
        _ = bridge_hdr

        sandbox_bin = _compile_single_unpriv(
            label="sandbox_exec",
            source=sandbox_src,
            build_dir=staging_root / "sandbox_build",
            final_dir=staging_root / "sandbox_bin",
            uid=BASELINE_UNPRIV_UID,
            gid=BASELINE_UNPRIV_GID,
            extra_flags=["-O2"],
        )
        base_bin = _compile_single_unpriv(
            label="baseline_worker",
            source=base_src,
            build_dir=staging_root / "base_build",
            final_dir=staging_root / "base_bin",
            uid=BASELINE_UNPRIV_UID,
            gid=BASELINE_UNPRIV_GID,
            extra_flags=["-O3", "-mavx2", "-mfma"],
        )
        try:
            cand_bin = _compile_candidate_separate_tus(
                harness_main_src=main_src,
                adapter_src=adapter_src,
                bridge_inc_dir=cand_src_dir,
                linear_op_cpp=linear_op_cpp,
                snapshot_root=snapshot_root,
                build_dir=staging_root / "cand_build",
                final_dir=staging_root / "cand_bin",
            )
        except Exception as exc:
            return _fail_closed(f"candidate compilation failed: {exc}")

        # 3. Phase-separated correctness gate:
        #    First compute all ground-truth references + ARM packed LUTs on baseline (zero candidate alive).
        _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, "correctness-baseline")
        corr_seeds: dict[str, int] = {}
        corr_refs: dict[str, dict[str, Any]] = {}
        base_w = _spawn("baseline", sandbox_bin, base_bin, BASELINE_UNPRIV_UID, BASELINE_UNPRIV_GID, "corr")
        for (
            cname, m, n, k, group_size, nbit, has_lut, has_zeros,
            has_bias, has_clamp, n_luts, stride_extra, const_row_mode,
        ) in CORRECTNESS_CASES:
            c_seed = secrets.randbits(63)
            corr_seeds[cname] = c_seed
            b_nonce = secrets.token_hex(12)
            b_cmd = (
                f"CORRECTNESS {b_nonce} {c_seed} {m} {n} {k} {group_size} {nbit} "
                f"{has_lut} {has_zeros} {has_bias} {has_clamp} {n_luts} {stride_extra} {const_row_mode} -"
            )
            b_resp, _, _ = base_w.rpc(
                b_cmd, expected_nonce=b_nonce, expected_event="correctness_done", timeout_sec=30.0
            )
            corr_refs[cname] = b_resp
        _close_and_reap(base_w)

        #    Next run candidate correctness + ARM pre-packed LUT interop (zero baseline alive).
        _assert_zero_uid_processes(BASELINE_UNPRIV_UID, "correctness-candidate")
        try:
            cand_w = _spawn("candidate", sandbox_bin, cand_bin, CANDIDATE_UNPRIV_UID, CANDIDATE_UNPRIV_GID, "corr")
        except Exception as exc:
            return _fail_closed(f"candidate worker startup/handshake failed: {exc}")

        nonce = secrets.token_hex(12)
        try:
            resp, _, _ = cand_w.rpc(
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

        arm_interop_bits_checked: set[int] = set()
        for (
            cname, m, n, k, group_size, nbit, has_lut, has_zeros,
            has_bias, has_clamp, n_luts, stride_extra, const_row_mode,
        ) in CORRECTNESS_CASES:
            c_seed = corr_seeds[cname]
            b_resp = corr_refs[cname]
            c_nonce = secrets.token_hex(12)
            c_cmd = (
                f"CORRECTNESS {c_nonce} {c_seed} {m} {n} {k} {group_size} {nbit} "
                f"{has_lut} {has_zeros} {has_bias} {has_clamp} {n_luts} {stride_extra} {const_row_mode} -"
            )
            try:
                c_resp, _, _ = cand_w.rpc(
                    c_cmd, expected_nonce=c_nonce, expected_event="correctness_done", timeout_sec=30.0
                )
                cand_w.assert_single_thread_and_pinned()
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

            if b_resp.get("packed_act_hex"):
                if not _verify_packed_activations_layout(
                    c_resp.get("packed_act_hex"),
                    b_resp["packed_act_hex"],
                    m=m,
                    k=k,
                    group_size=group_size,
                    has_zeros=has_zeros,
                    const_row_mode=const_row_mode,
                ):
                    return _fail_closed(
                        f"packed_activations byte-layout mismatch vs ARM mr=1 format on case {cname!r}",
                        details={"failed_case": cname, "seed": c_seed},
                    )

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
                        arm_resp, _, _ = cand_w.rpc(
                            arm_cmd, expected_nonce=arm_nonce, expected_event="correctness_done", timeout_sec=30.0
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
        _close_and_reap(cand_w)

        def _gen_round_foreign_weights(round_tag: str) -> list[dict[str, Any]]:
            """Generate brand-new foreign packed weights via trusted baseline (zero candidate alive)."""
            _assert_zero_uid_processes(CANDIDATE_UNPRIV_UID, f"gen-weights-{round_tag}")
            bw = _spawn("baseline", sandbox_bin, base_bin, BASELINE_UNPRIV_UID, BASELINE_UNPRIV_GID, f"gen_{round_tag}")
            items: list[dict[str, Any]] = []
            try:
                for (
                    wname, m, n, k, group_size, nbit, has_lut, has_zeros, has_bias, has_clamp, n_mats
                ) in BENCH_WORKLOADS:
                    w_seed = secrets.randbits(63)
                    a_seed = secrets.randbits(63)
                    salt = secrets.randbits(63)
                    g_nonce = secrets.token_hex(12)
                    g_resp, _, pw_bytes = bw.rpc(
                        f"GEN_FOREIGN_WEIGHTS {g_nonce} {w_seed} {n} {k} {group_size} {nbit} "
                        f"{has_lut} {has_zeros} {has_bias} {n_mats}",
                        expected_nonce=g_nonce,
                        expected_event="foreign_weights_ready",
                        trailing_bytes_key="total_bytes",
                        timeout_sec=30.0,
                    )
                    items.append({
                        "wname": wname,
                        "m": m,
                        "n": n,
                        "k": k,
                        "group_size": group_size,
                        "nbit": nbit,
                        "has_lut": has_lut,
                        "has_zeros": has_zeros,
                        "has_bias": has_bias,
                        "has_clamp": has_clamp,
                        "n_mats": n_mats,
                        "w_seed": w_seed,
                        "a_seed": a_seed,
                        "salt": salt,
                        "pw_bytes_each": int(g_resp["pw_bytes_each"]),
                        "pw_bytes": pw_bytes,
                    })
            finally:
                _close_and_reap(bw)
            return items

        def _run_phase(
            *,
            mode: str,
            bin_path: Path,
            uid: int,
            gid: int,
            other_uid: int,
            tag: str,
            items: list[dict[str, Any]],
            enforce_cpu_ratio: bool,
        ) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
            _assert_zero_uid_processes(other_uid, f"{mode}-phase-{tag}")
            w = _spawn(mode, sandbox_bin, bin_path, uid, gid, tag)
            resps: dict[str, dict[str, Any]] = {}
            dts: dict[str, float] = {}
            try:
                for it in items:
                    nonce = secrets.token_hex(12)
                    cmd = (
                        f"RUN_BENCH_FOREIGN {nonce} {it['a_seed']} {it['salt']} "
                        f"{it['m']} {it['n']} {it['k']} {it['group_size']} {it['nbit']} "
                        f"{it['has_lut']} {it['has_zeros']} {it['has_bias']} {it['has_clamp']} "
                        f"{it['n_mats']} {it['pw_bytes_each']}"
                    )
                    resp, dt, _ = w.rpc(
                        cmd,
                        expected_nonce=nonce,
                        expected_event="bench_done",
                        binary_payload=it["pw_bytes"],
                        timeout_sec=60.0,
                        enforce_cpu_ratio=enforce_cpu_ratio,
                    )
                    resps[it["wname"]] = resp
                    dts[it["wname"]] = dt
            finally:
                _close_and_reap(w)
            return resps, dts

        # 4. Warmup round with fresh foreign weights and fresh seeds.
        for wr in range(WARMUP_ROUNDS):
            w_items = _gen_round_foreign_weights(f"warm{wr}")
            b_resps, _ = _run_phase(
                mode="baseline", bin_path=base_bin, uid=BASELINE_UNPRIV_UID, gid=BASELINE_UNPRIV_GID,
                other_uid=CANDIDATE_UNPRIV_UID, tag=f"warm{wr}", items=w_items, enforce_cpu_ratio=False,
            )
            try:
                c_resps, _ = _run_phase(
                    mode="candidate", bin_path=cand_bin, uid=CANDIDATE_UNPRIV_UID, gid=CANDIDATE_UNPRIV_GID,
                    other_uid=BASELINE_UNPRIV_UID, tag=f"warm{wr}", items=w_items, enforce_cpu_ratio=True,
                )
            except Exception as exc:
                return _fail_closed(f"candidate failed during warmup round {wr}: {exc}")
            for it in w_items:
                ok, err_msg = _verify_bench_outputs(
                    it["wname"], b_resps[it["wname"]], c_resps[it["wname"]],
                    it["n_mats"] * it["m"] * it["n"],
                )
                if not ok:
                    return _fail_closed(f"warmup verification failed: {err_msg}")

        # 5. Timed rounds with strict phase separation, round interleaving, and pinned CPU drift probe.
        probe_pre_sec = 0.0
        probe_post_sec = 0.0
        probe_drift = 1.0
        probe_attempt = 0
        base_round_secs: list[float] = []
        cand_round_secs: list[float] = []
        base_wl_secs: dict[str, list[float]] = {}
        cand_wl_secs: dict[str, list[float]] = {}

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            probe_attempt = attempt
            base_round_secs = []
            cand_round_secs = []
            base_wl_secs = {w[0]: [] for w in BENCH_WORKLOADS}
            cand_wl_secs = {w[0]: [] for w in BENCH_WORKLOADS}

            # Pre-generate all 5 rounds' foreign packed weights BEFORE starting the drift probe window
            # (still zero candidate processes alive!).
            all_round_items = [
                _gen_round_foreign_weights(f"a{attempt}_r{r}") for r in range(TIMED_ROUNDS)
            ]

            probe_pre_sec = _cpu_hardware_probe(pin_cpu)

            for r in range(TIMED_ROUNDS):
                items = all_round_items[r]
                cand_first = (r % 2) == 1
                if cand_first:
                    try:
                        c_resps, c_dts = _run_phase(
                            mode="candidate", bin_path=cand_bin,
                            uid=CANDIDATE_UNPRIV_UID, gid=CANDIDATE_UNPRIV_GID,
                            other_uid=BASELINE_UNPRIV_UID, tag=f"a{attempt}_r{r}",
                            items=items, enforce_cpu_ratio=True,
                        )
                    except Exception as exc:
                        return _fail_closed(f"candidate failed on round {r}: {exc}")
                    b_resps, b_dts = _run_phase(
                        mode="baseline", bin_path=base_bin,
                        uid=BASELINE_UNPRIV_UID, gid=BASELINE_UNPRIV_GID,
                        other_uid=CANDIDATE_UNPRIV_UID, tag=f"a{attempt}_r{r}",
                        items=items, enforce_cpu_ratio=False,
                    )
                else:
                    b_resps, b_dts = _run_phase(
                        mode="baseline", bin_path=base_bin,
                        uid=BASELINE_UNPRIV_UID, gid=BASELINE_UNPRIV_GID,
                        other_uid=CANDIDATE_UNPRIV_UID, tag=f"a{attempt}_r{r}",
                        items=items, enforce_cpu_ratio=False,
                    )
                    try:
                        c_resps, c_dts = _run_phase(
                            mode="candidate", bin_path=cand_bin,
                            uid=CANDIDATE_UNPRIV_UID, gid=CANDIDATE_UNPRIV_GID,
                            other_uid=BASELINE_UNPRIV_UID, tag=f"a{attempt}_r{r}",
                            items=items, enforce_cpu_ratio=True,
                        )
                    except Exception as exc:
                        return _fail_closed(f"candidate failed on round {r}: {exc}")

                b_tot = 0.0
                c_tot = 0.0
                for it in items:
                    wname = it["wname"]
                    ok, err_msg = _verify_bench_outputs(
                        wname, b_resps[wname], c_resps[wname],
                        it["n_mats"] * it["m"] * it["n"],
                    )
                    if not ok:
                        return _fail_closed(
                            f"timed round {r} output verification failed: {err_msg}",
                            details={"round": r, "workload": wname},
                        )
                    b_tot += b_dts[wname]
                    c_tot += c_dts[wname]
                    base_wl_secs[wname].append(b_dts[wname])
                    cand_wl_secs[wname].append(c_dts[wname])
                base_round_secs.append(b_tot)
                cand_round_secs.append(c_tot)

            probe_post_sec = _cpu_hardware_probe(pin_cpu)
            probe_drift = abs(probe_post_sec - probe_pre_sec) / min(probe_pre_sec, probe_post_sec)
            if probe_drift <= MAX_CPU_PROBE_DRIFT:
                break
            if attempt < MAX_PROBE_ATTEMPTS:
                time.sleep(min(2.0, 0.4 * attempt))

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

        # 6. Aggregate robust median speedup on pure zero-floor continuous roofline.
        base_med_sec = float(statistics.median(base_round_secs))
        cand_med_sec = float(statistics.median(cand_round_secs))
        pooled_speedup = base_med_sec / cand_med_sec
        score = _roofline_score(pooled_speedup)

        per_workload: dict[str, dict[str, float]] = {}
        rubric: dict[str, float] = {
            "correctness_gate": 1.0,
            "throughput_roofline": score,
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
            "timing_authority": "parent_perf_counter_cloexec_pipe_phase_separated",
            "pinned_cpu": pin_cpu,
            "seccomp_single_thread": True,
            "foreign_packed_weights_in_timed_rpc": True,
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
            f"probe_drift={probe_drift:.2%} cpu={pin_cpu}",
            flush=True,
        )
        return 0
    finally:
        for w in list(active_workers):
            w.close()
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
