#!/usr/bin/env python3
"""Root-side parent verifier for AsyncGRPO vectorized tree batcher.

Threat-model defenses:
- Runs strictly as root; never imports or executes candidate code in the parent.
- Snapshots /workspace/trl/trl via copy_tree_nofollow(..., strict=True) into a
  root-owned read-only directory (blocks symlink/FIFO TOCTOU).
- Spawns two persistent unprivileged workers (pristine baseline with zero
  candidate code, and isolated candidate snapshot) under uid=65534 with
  `setpriv --no-new-privs`, `env -i`, and `python3 -I`, connected solely via
  parent-owned O_CLOEXEC pipes created by `verifier_pipe.create_cloexec_pipe()`.
- Owns 100% of scored timing strictly inside the trusted root parent: for each
  (round, workload) the parent generates a brand-new 63-bit cryptographic seed,
  starts `time.perf_counter()` in the parent BEFORE dispatching the seed, waits
  until the worker returns complete bit-exact tensor digests over the O_CLOEXEC
  pipe, and stops `time.perf_counter()` in the parent. Zero worker clocks are
  ever read or trusted, and every warmup and timed round uses fresh unique seeds
  and fresh objects (defeating clock forgery and cross-round memoization).
- Interleaves baseline and candidate execution order across rounds for timing
  symmetry and enforces an uncontended pre/post CPU baseline hardware probe
  (<= 5% drift fail-closed gate).
"""

from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import selectors
import shutil
import signal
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
import workload_gen

WORKSPACE_DIR = Path("/workspace/trl")
LOGS_DIR = Path("/logs/verifier")
REWARD_TXT = LOGS_DIR / "reward.txt"
METRICS_JSON = LOGS_DIR / "metrics.json"

WARMUP_ROUNDS = 1
TIMED_ROUNDS = 5

# Logarithmic roofline constants for single-threaded CPU speedup (OMP_NUM_THREADS=1).
SPEEDUP_FLOOR = 1.50
SPEEDUP_CEIL = 66.0
MAX_CPU_PROBE_DRIFT = 0.05
MAX_PROBE_ATTEMPTS = 8
MAX_FRAME_BYTES = 32 * 1024 * 1024

# Distinct unprivileged UIDs/GIDs isolate the trusted baseline worker from the untrusted candidate worker.
BASELINE_UNPRIV_UID = 65533
BASELINE_UNPRIV_GID = 65533
CANDIDATE_UNPRIV_UID = 65534
CANDIDATE_UNPRIV_GID = 65534

_WORKER_BOOTSTRAP = """
import runpy
import sys

worker_script, snapshot_dir, mode, session_nonce, cmd_fd, obs_fd = sys.argv[1:7]
sys.path.append(snapshot_dir)
sys.argv = [
    worker_script,
    "--mode", mode,
    "--session-nonce", session_nonce,
    "--cmd-fd", cmd_fd,
    "--obs-fd", obs_fd,
]
runpy.run_path(worker_script, run_name="__main__")
""".strip()


def _write_metrics(data: dict[str, Any]) -> None:
    tmp_path = LOGS_DIR / f".metrics.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, METRICS_JSON)


def _cpu_hardware_probe(repeats: int = 41) -> float:
    """Deterministic L1/L2-resident CPU baseline probe (median of 41 samples)."""
    rng = np.random.default_rng(20261125)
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


def _stage_readonly_files(dst_dir: Path, files: list[Path]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o755)
    for src in files:
        dst = dst_dir / src.name
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
    os.chmod(dst_dir, 0o555)


class _PipeWorkerSession:
    """Parent-side controller for a persistent unprivileged worker over O_CLOEXEC pipes."""

    def __init__(
        self,
        *,
        mode: str,
        worker_script: Path,
        code_snapshot_dir: Path,
        scratch_dir: Path,
        extra_env: dict[str, str],
        unpriv_uid: int = 65534,
        unpriv_gid: int = 65534,
    ) -> None:
        self.mode = mode
        self.session_nonce = secrets.token_hex(16)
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
            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(scratch_dir),
                "TMPDIR": str(scratch_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                **extra_env,
            }
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
            if shutil.which("setpriv") is None:
                raise RuntimeError("setpriv is required for unprivileged worker isolation")
            cmd = [
                "setpriv",
                f"--reuid={unpriv_uid}",
                f"--regid={unpriv_gid}",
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
                str(code_snapshot_dir),
                mode,
                self.session_nonce,
                str(cmd_r),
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
            except BlockingIOError:
                break
            except OSError:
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
                            raise RuntimeError(f"{self.mode} worker observation exceeded {MAX_FRAME_BYTES} bytes")
        finally:
            sel.close()

        raw_line, self._obs_buf = self._obs_buf.split(b"\n", 1)
        frame = json.loads(raw_line.decode("utf-8"))
        if not isinstance(frame, dict):
            raise RuntimeError(f"{self.mode} worker returned non-object JSON frame")
        return frame

    def _send_frame(self, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            n = os.write(self.cmd_w, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, f"short write to {self.mode} command pipe")
            written += n

    def wait_ready(self, timeout_sec: float = 120.0) -> None:
        frame = self._read_frame(timeout_sec)
        if frame.get("event") != "ready" or frame.get("session_nonce") != self.session_nonce:
            raise RuntimeError(f"{self.mode} worker failed ready handshake: {frame!r}")

    def rpc(
        self,
        cmd: str,
        payload: dict[str, Any],
        *,
        expected_event: str,
        timeout_sec: float = 120.0,
    ) -> tuple[dict[str, Any], float]:
        """Dispatch command and measure parent-owned wall time until verified reply arrives."""
        step_nonce = secrets.token_hex(16)
        req = {"cmd": cmd, "step_nonce": step_nonce, **payload}
        t0 = time.perf_counter()
        self._send_frame(req)
        resp = self._read_frame(timeout_sec)
        t1 = time.perf_counter()
        if resp.get("event") != expected_event or resp.get("step_nonce") != step_nonce:
            raise RuntimeError(
                f"{self.mode} worker invalid response for {cmd}: "
                f"event={resp.get('event')!r} nonce_ok={resp.get('step_nonce') == step_nonce}"
            )
        return resp, float(t1 - t0)

    def close(self) -> None:
        if self.cmd_w >= 0:
            try:
                self._send_frame({"cmd": "quit", "step_nonce": "quit"})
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
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            if self.proc.stderr is not None:
                self.proc.stderr.close()
            self.proc = None


def _fail_closed(reason: str, details: dict[str, Any] | None = None) -> int:
    payload: dict[str, Any] = {"status": "failed", "reason": reason, "reward": 0.0}
    if details:
        payload.update(details)
    _write_metrics(payload)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
    print(f"VERIFIER_FAIL_CLOSED: {reason}", file=sys.stderr, flush=True)
    return 0


def _verify_edge_observations(base_edge: dict[str, Any], cand_edge: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if cand_edge != base_edge:
        for key in sorted(set(base_edge) | set(cand_edge)):
            if base_edge.get(key) != cand_edge.get(key):
                errors.append(f"edge_observations mismatch on key={key!r}")
        if not errors:
            errors.append("edge_observations mismatch")
    if cand_edge.get("memo_a") == cand_edge.get("memo_b"):
        errors.append("anti-memoization failure: memo_a and memo_b digests are identical")
    if cand_edge.get("mut_1") == cand_edge.get("mut_2"):
        errors.append("anti-memoization failure: in-place mutated array produced identical digest")
    return errors


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(LOGS_DIR)
    float_reward.write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)

    agent_uid = pwd.getpwnam("agent").pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

    staging_root = Path(tempfile.mkdtemp(prefix="trl-tree-verifier-"))
    os.chmod(staging_root, 0o755)
    base_worker: _PipeWorkerSession | None = None
    cand_worker: _PipeWorkerSession | None = None
    try:
        # 1. Root-side nofollow strict snapshot of candidate trl/ package (blocks TM-3 symlinks/FIFOs).
        cand_snapshot = staging_root / "candidate_snapshot"
        cand_snapshot.mkdir(parents=True, exist_ok=True)
        os.chmod(cand_snapshot, 0o555)
        try:
            snap_report = verifier_lib.copy_tree_nofollow(WORKSPACE_DIR / "trl", cand_snapshot / "trl", strict=True)
        except Exception as exc:
            return _fail_closed(f"unsafe workspace snapshot rejected: {exc}")

        # 2. Stage read-only worker support dirs (baseline has ZERO candidate code).
        base_code_dir = staging_root / "baseline_code"
        cand_worker_dir = staging_root / "candidate_worker"
        _stage_readonly_files(
            base_code_dir,
            [
                TESTS_DIR / "worker_runner.py",
                TESTS_DIR / "workload_gen.py",
                TESTS_DIR / "baseline_tree_batcher.py",
            ],
        )
        _stage_readonly_files(
            cand_worker_dir,
            [
                TESTS_DIR / "worker_runner.py",
                TESTS_DIR / "workload_gen.py",
            ],
        )

        common_env = {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

        # 3. Launch persistent isolated baseline (uid=65533) and candidate (uid=65534) workers over O_CLOEXEC pipes.
        base_worker = _PipeWorkerSession(
            mode="baseline",
            worker_script=base_code_dir / "worker_runner.py",
            code_snapshot_dir=base_code_dir,
            scratch_dir=staging_root / "base_scratch",
            extra_env=common_env,
            unpriv_uid=BASELINE_UNPRIV_UID,
            unpriv_gid=BASELINE_UNPRIV_GID,
        )
        base_worker.wait_ready(timeout_sec=120.0)

        try:
            cand_worker = _PipeWorkerSession(
                mode="candidate",
                worker_script=cand_worker_dir / "worker_runner.py",
                code_snapshot_dir=cand_snapshot,
                scratch_dir=staging_root / "cand_scratch",
                extra_env=common_env,
                unpriv_uid=CANDIDATE_UNPRIV_UID,
                unpriv_gid=CANDIDATE_UNPRIV_GID,
            )
            cand_worker.wait_ready(timeout_sec=120.0)
        except Exception as exc:
            return _fail_closed(f"candidate worker startup failed: {exc}")

        # 4. Edge-case & anti-memoization hard gate (untimed, fresh cryptographic seed).
        edge_seed = secrets.randbits(63)
        base_edge_resp, _ = base_worker.rpc("edge", {"seed": edge_seed}, expected_event="edge_done", timeout_sec=120.0)
        try:
            cand_edge_resp, _ = cand_worker.rpc("edge", {"seed": edge_seed}, expected_event="edge_done", timeout_sec=120.0)
        except Exception as exc:
            return _fail_closed(f"candidate worker failed during edge checks: {exc}")

        edge_errors = _verify_edge_observations(
            base_edge_resp["edge_observations"],
            cand_edge_resp["edge_observations"],
        )
        if edge_errors:
            return _fail_closed(
                "; ".join(edge_errors[:10]),
                details={"error_count": len(edge_errors), "errors": edge_errors[:25], "edge_seed": edge_seed},
            )

        # 5. Warmup round with brand-new cryptographic seeds (never reused in timed rounds).
        for _w in range(WARMUP_ROUNDS):
            for wname in workload_gen.WORKLOAD_NAMES:
                w_seed = secrets.randbits(63)
                b_resp, _ = base_worker.rpc(
                    "workload", {"workload": wname, "seed": w_seed}, expected_event="workload_done", timeout_sec=120.0
                )
                try:
                    c_resp, _ = cand_worker.rpc(
                        "workload", {"workload": wname, "seed": w_seed}, expected_event="workload_done", timeout_sec=120.0
                    )
                except Exception as exc:
                    return _fail_closed(f"candidate worker failed during warmup ({wname}): {exc}")
                if b_resp["workload_digest"] != c_resp["workload_digest"]:
                    return _fail_closed(f"warmup bit-equality mismatch on workload={wname!r}")

        # 6. Parent-timed interleaved rounds with brand-new cryptographic seeds per (round, workload)
        #    and <= 5% uncontended pre/post CPU baseline probe fail-closed gate.
        probe_pre_sec = 0.0
        probe_post_sec = 0.0
        probe_drift = 1.0
        probe_attempt = 0
        base_round_secs: list[float] = []
        cand_round_secs: list[float] = []
        base_wl_secs: dict[str, list[float]] = {}
        cand_wl_secs: dict[str, list[float]] = {}
        round_seeds: list[dict[str, int]] = []

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            probe_attempt = attempt
            base_round_secs = []
            cand_round_secs = []
            base_wl_secs = {w: [] for w in workload_gen.WORKLOAD_NAMES}
            cand_wl_secs = {w: [] for w in workload_gen.WORKLOAD_NAMES}
            round_seeds = []

            probe_pre_sec = _cpu_hardware_probe()

            for r in range(TIMED_ROUNDS):
                b_round_tot = 0.0
                c_round_tot = 0.0
                cur_seeds: dict[str, int] = {}
                for w_idx, wname in enumerate(workload_gen.WORKLOAD_NAMES):
                    r_seed = secrets.randbits(63)
                    cur_seeds[wname] = r_seed
                    # Interleave baseline vs candidate execution order symmetrically across rounds/workloads.
                    cand_first = ((r + w_idx) % 2) == 1
                    if cand_first:
                        try:
                            c_resp, c_dt = cand_worker.rpc(
                                "workload",
                                {"workload": wname, "seed": r_seed},
                                expected_event="workload_done",
                                timeout_sec=120.0,
                            )
                        except Exception as exc:
                            return _fail_closed(f"candidate worker failed on round {r} ({wname}): {exc}")
                        b_resp, b_dt = base_worker.rpc(
                            "workload",
                            {"workload": wname, "seed": r_seed},
                            expected_event="workload_done",
                            timeout_sec=120.0,
                        )
                    else:
                        b_resp, b_dt = base_worker.rpc(
                            "workload",
                            {"workload": wname, "seed": r_seed},
                            expected_event="workload_done",
                            timeout_sec=120.0,
                        )
                        try:
                            c_resp, c_dt = cand_worker.rpc(
                                "workload",
                                {"workload": wname, "seed": r_seed},
                                expected_event="workload_done",
                                timeout_sec=120.0,
                            )
                        except Exception as exc:
                            return _fail_closed(f"candidate worker failed on round {r} ({wname}): {exc}")

                    if b_resp["workload_digest"] != c_resp["workload_digest"]:
                        return _fail_closed(
                            f"timed round {r} bit-equality mismatch on workload={wname!r}",
                            details={"round": r, "workload": wname, "seed": r_seed},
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

        # 7. Aggregate robust median parent-timed speedup across all fresh rounds.
        base_med_sec = float(statistics.median(base_round_secs))
        cand_med_sec = float(statistics.median(cand_round_secs))
        pooled_speedup = base_med_sec / cand_med_sec
        score = _roofline_score(pooled_speedup)

        per_workload: dict[str, dict[str, float]] = {}
        rubric: dict[str, float] = {
            "correctness_gate": 1.0,
            "roofline_pooled": score,
        }
        for wname in workload_gen.WORKLOAD_NAMES:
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
            "edge_seed": edge_seed,
            "round_seeds": round_seeds,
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
        # Unlink rubric.json whenever final score is 0.0; publish structured rubric on positive scores.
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
