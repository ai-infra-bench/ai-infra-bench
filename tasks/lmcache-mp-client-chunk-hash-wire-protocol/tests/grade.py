#!/usr/bin/env python3
"""Trusted root-parent Verify v2 grader for lmcache-mp-client-chunk-hash-wire-protocol.

Security & measurement contract:
- Never imports candidate `lmcache` code in the root parent process.
- Full-tree `O_NOFOLLOW` scan on the candidate workspace rejecting planted symlinks
  and special files (allowing only exact unchanged upstream symlinks).
- Builds pristine root-owned read-only baseline (`/opt/lmcache-orig`) and candidate
  snapshots (preserving pristine compiled `lmcache_native*.so` and `_proto_gen/*_pb2.py`).
- Stages ONLY `worker.py` and `ipc_harness.py` into a root-owned `0555` staging dir
  so `/tests` remains strictly `0700` root-only.
- Runs strictly non-overlapping `uid=65533` (baseline) vs `uid=65534` (candidate)
  `CommitThenRevealSession` workers with `phase_isolator.isolate_phase` barriers.
- Polls kernel `/proc/<pid>/status` (`VmRSS`) in the trusted parent during the
  high-cardinality churn phase to enforce a hard bounded-memory LRU gate.
- Brackets multi-round (`>= 5`) parent-timed benchmarking with a dual-sided pre/post
  hardware drift gate (`profiler.measure_with_drift_gate`) and fresh cryptographic
  per-round seeds/salts verifying exact salted SHA-256 wire & ObjectKey parity.
- Publishes atomic mode-0644 `reward.txt`, `reward.json`, and `rubric.json` using
  anti-double-concave `roofline_log_bounded` + `coupled_min_floor_score`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward  # noqa: E402
import ipc_harness  # noqa: E402
import phase_isolator  # noqa: E402
import profiler  # noqa: E402
import verifier_lib  # noqa: E402

BASELINE_UID = 65533
CANDIDATE_UID = 65534
AGENT_USER = os.environ.get("TASK_AGENT_USER", "agent")
WORKER_SCRIPT = TESTS_DIR / "worker.py"

WARMUP_ROUNDS = 1
TIMED_ROUNDS = 5
MAX_DRIFT = 0.25
# Hard kernel RSS delta cap during 4,000-request churn with max_requests=128 (~10 MiB bounded vs ~280 MiB leaked)
MAX_CHURN_RSS_DELTA_BYTES = 96 * 1024 * 1024

# Physically grounded bounded roofline anchors (zero double concavity with coupled_min_floor_score):
# - Throughput speedup: 1.0x (baseline token path) -> 7.5x (hardware BLAKE3 + shared-prefix ceiling)
# - Wire payload reduction: 1.0x (baseline token_bytes) -> 32.0x (4*256 token bytes / 32-byte BLAKE3 digest)
SPEEDUP_CEILING = 7.5
WIRE_RATIO_CEILING = 32.0

REQUIRED_CORRECTNESS_CHECKS: tuple[str, ...] = (
    "chunk_hash_bytes_32",
    "reexport_identity",
    "lmcache_chunk_hashes_parity",
    "key_mutual_exclusion",
    "key_hash_length_alignment",
    "key_properties_and_unfull",
    "key_hash_count_validation",
    "chunk_hash_cache_behavior",
    "reject_non_blake3_server",
    "session_parity_and_bounds",
    "server_resolution_parity",
    "server_hash_count_enforcement",
    "reject_mp_tokens_subscribers",
    "atom_legacy_and_optin_guard",
    "atom_optin_and_caller_hashes",
)

# Exact upstream symlinks present in LMCache at base commit 5531040e89ca.
UPSTREAM_ALLOWED_SYMLINKS: dict[str, str] = {
    "CLAUDE.md": "AGENTS.md",
    ".agents/skills": "../.claude/skills",
    "lmcache/v1/distributed/bitmap_ops/README.md": "README.md",
}


def _read_regular_file_nofollow(path: Path) -> bytes:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"unsafe non-regular file rejected: {path}")
    if st.st_nlink != 1:
        raise RuntimeError(f"multiply-linked file rejected: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"non-regular file after open: {path}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _write_readonly_file(path: Path, data: bytes, mode: int = 0o444) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise RuntimeError(f"short write creating {path}")
            sent += n
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _scan_candidate_repo_clean(cand_root: Path, base_root: Path) -> None:
    """Reject planted symlinks and special files anywhere in cand_root."""
    if not cand_root.is_dir() or cand_root.is_symlink():
        raise RuntimeError(f"invalid candidate repo root: {cand_root}")
    for dirpath, dirnames, filenames in os.walk(cand_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_root)
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in list(dirnames) + list(filenames):
            entry = cur / name
            rel = (rel_dir / name if str(rel_dir) != "." else Path(name)).as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if name in dirnames:
                    dirnames.remove(name)
                target = os.readlink(entry)
                if rel.startswith("docs/design/"):
                    continue
                if rel in UPSTREAM_ALLOWED_SYMLINKS:
                    continue
                base_entry = base_root / rel
                try:
                    bst = base_entry.lstat()
                    if stat.S_ISLNK(bst.st_mode) and os.readlink(base_entry) == target:
                        continue
                except FileNotFoundError:
                    pass
                raise RuntimeError(f"planted symlink rejected in candidate repo: {rel} -> {target}")
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise RuntimeError(f"unsupported special file rejected: {rel}")


def _collect_pkg_files(pkg_dir: Path) -> dict[str, tuple[bytes, int]]:
    out: dict[str, tuple[bytes, int]] = {}
    for dirpath, dirnames, filenames in os.walk(pkg_dir, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(pkg_dir)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if d in ("__pycache__", ".pytest_cache"):
                dirnames.remove(d)
                continue
            if stat.S_ISLNK(st.st_mode):
                dirnames.remove(d)
                raise RuntimeError(f"symlink directory rejected in lmcache: {rel_dir / d}")
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected in lmcache: {dp}")
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            fp = cur / f
            rel = (rel_dir / f if str(rel_dir) != "." else Path(f)).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                if rel == "v1/distributed/bitmap_ops/README.md":
                    continue
                raise RuntimeError(f"symlink file rejected in lmcache: {rel}")
            is_exec = bool(st.st_mode & 0o111) or f.endswith(".so")
            mode = 0o555 if is_exec else 0o444
            out[rel] = (_read_regular_file_nofollow(fp), mode)
    return out


def _materialize_readonly_pkg(files: dict[str, tuple[bytes, int]], dst_root: Path) -> None:
    dst_pkg = dst_root / "lmcache"
    dst_pkg.mkdir(parents=True, exist_ok=False)
    for rel, (data, mode) in sorted(files.items()):
        _write_readonly_file(dst_pkg / rel, data, mode=mode)
    # Lock down directories to 0555
    for dirpath, _dirnames, _filenames in os.walk(dst_root, topdown=False, followlinks=False):
        os.chmod(dirpath, 0o555)


def _build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> None:
    _scan_candidate_repo_clean(cand_repo, baseline_repo)
    base_pkg = baseline_repo / "lmcache"
    cand_pkg = cand_repo / "lmcache"
    if not base_pkg.is_dir():
        raise FileNotFoundError(f"missing baseline lmcache package: {base_pkg}")
    if not cand_pkg.is_dir():
        raise FileNotFoundError(f"missing candidate lmcache package: {cand_pkg}")

    base_files = _collect_pkg_files(base_pkg)
    cand_files_raw = _collect_pkg_files(cand_pkg)

    # Candidate snapshot takes candidate Python/proto source files while locking
    # compiled native extensions (.so) and generated _pb2.py strictly to pristine baseline.
    cand_files: dict[str, tuple[bytes, int]] = {}
    for rel, item in cand_files_raw.items():
        if rel.endswith(".so") or rel.endswith("_pb2.py") or rel.endswith("_pb2_grpc.py"):
            continue
        cand_files[rel] = item
    for rel, item in base_files.items():
        if rel.endswith(".so") or rel.endswith("_pb2.py") or rel.endswith("_pb2_grpc.py"):
            cand_files[rel] = item

    _materialize_readonly_pkg(base_files, base_snap)
    _materialize_readonly_pkg(cand_files, cand_snap)


def _read_proc_rss_bytes(pid: int) -> int | None:
    """Read Linux `/proc/<pid>/status` VmRSS in bytes (None on non-/proc platforms)."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        text = status_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


class _ParentRssMonitor:
    """Continuous parent-thread `/proc/<pid>/status` VmRSS peak tracker."""

    def __init__(self, pid: int, poll_interval_sec: float = 0.01) -> None:
        self._pid = pid
        self._poll = poll_interval_sec
        self._stop = threading.Event()
        self._baseline: int | None = None
        self._peak: int = 0
        self._samples: int = 0
        self._thread: threading.Thread | None = None

    def capture_baseline(self) -> int | None:
        val = _read_proc_rss_bytes(self._pid)
        self._baseline = val
        if val is not None:
            self._peak = max(self._peak, val)
            self._samples += 1
        return val

    def _run(self) -> None:
        while not self._stop.is_set():
            val = _read_proc_rss_bytes(self._pid)
            if val is not None:
                if val > self._peak:
                    self._peak = val
                self._samples += 1
            self._stop.wait(self._poll)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[int | None, int | None, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        final_val = _read_proc_rss_bytes(self._pid)
        if final_val is not None:
            self._peak = max(self._peak, final_val)
            self._samples += 1
        if self._baseline is None:
            return None, None, self._samples
        delta = max(0, self._peak - self._baseline)
        return self._peak, delta, self._samples


def _isolate_uids(uids: tuple[int, ...]) -> None:
    if os.geteuid() != 0 or not Path("/proc").is_dir():
        return
    for uid in uids:
        phase_isolator.isolate_phase(uid, check_gpu=False)


def _write_report(report_path: Path | None, payload: dict[str, Any]) -> None:
    if payload.get("reward", 0.0) == 0.0:
        print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if report_path is None:
        return
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, report_path)


def grade(
    cand_repo: Path,
    baseline_repo: Path,
    reward_txt: Path,
    report_path: Path | None,
    *,
    python_bin: str = sys.executable,
) -> int:
    if os.geteuid() == 0:
        verifier_lib.sanitize_verifier_log_dir(reward_txt.parent)
    else:
        reward_txt.parent.mkdir(parents=True, exist_ok=True)
    float_reward.write_float_reward_atomic(reward_txt, 0.0, also_write_json=True, rubric=None)

    hard_gates: dict[str, bool] = {
        "agent_isolated": False,
        "snapshot_clean": False,
        "correctness_and_invariants": False,
        "memory_churn_bounded": False,
        "wire_and_result_parity": False,
        "tamper_free": False,
        "drift_stable": False,
        "workers_clean_exit": False,
    }
    report: dict[str, Any] = {
        "hard_gates": hard_gates,
        "reward": 0.0,
    }

    # 1. Fail-closed agent/worker UID isolation (on root Linux containers).
    try:
        if os.geteuid() == 0 and Path("/proc").is_dir():
            agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
            verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
            _isolate_uids((BASELINE_UID, CANDIDATE_UID))
        hard_gates["agent_isolated"] = True
    except (phase_isolator.PhaseIsolationError, ValueError, RuntimeError) as exc:
        report["error"] = f"phase isolation failed: {exc}"
        _write_report(report_path, report)
        float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
        return 0

    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    with tempfile.TemporaryDirectory(prefix="verify-v2-lmcache-") as work_tmp:
        work_root = Path(work_tmp)
        os.chmod(work_root, 0o755)
        try:
            base_snap = work_root / "baseline_snap"
            cand_snap = work_root / "candidate_snap"
            try:
                _build_snapshots(baseline_repo, cand_repo, base_snap, cand_snap)
                hard_gates["snapshot_clean"] = True
            except Exception as exc:
                report["error"] = f"snapshot rejected: {exc}"
                _write_report(report_path, report)
                float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
                return 0

            worker_stage = ipc_harness.stage_readonly_worker_dir(
                work_root,
                [WORKER_SCRIPT, Path(ipc_harness.__file__)],
            )
            staged_worker = worker_stage / WORKER_SCRIPT.name

            # 2. Phase 1: Candidate Correctness, Protocol Invariants, and Kernel-RSS Memory Churn
            _isolate_uids((CANDIDATE_UID,))
            tamper_ok = True
            try:
                with ipc_harness.CommitThenRevealSession(
                    staged_worker,
                    cand_snap,
                    init_payload={"mode": "candidate"},
                    python_bin=python_bin,
                    timeout_sec=120.0,
                    unpriv_uid=CANDIDATE_UID,
                    unpriv_gid=CANDIDATE_UID,
                    extra_env=worker_env,
                ) as cand_check_sess:
                    if not cand_check_sess.ready_metadata.get("tamper_free", False):
                        tamper_ok = False
                    corr_seed = secrets.randbelow(1 << 30) + 1
                    corr_salt = secrets.token_hex(16)
                    corr_res = cand_check_sess.execute_round(
                        0,
                        {
                            "task_op": "correctness_and_invariants",
                            "seed": corr_seed,
                            "salt": corr_salt,
                        },
                    )
                    corr_obs = corr_res.observation
                    checks_map = corr_obs.get("checks", {})
                    if not corr_obs.get("tamper_free", False):
                        tamper_ok = False
                    all_checks_ok = isinstance(checks_map, dict) and all(
                        bool(checks_map.get(k, False)) for k in REQUIRED_CORRECTNESS_CHECKS
                    )
                    hard_gates["correctness_and_invariants"] = all_checks_ok
                    report["correctness_checks"] = checks_map

                    # Memory churn with parent-owned /proc VmRSS monitoring
                    worker_pid = cand_check_sess.pid
                    rss_mon = _ParentRssMonitor(worker_pid) if worker_pid is not None else None
                    if rss_mon is not None:
                        rss_mon.capture_baseline()
                        rss_mon.start()
                    try:
                        churn_res = cand_check_sess.execute_round(
                            1,
                            {
                                "task_op": "memory_churn",
                                "seed": secrets.randbelow(1 << 30) + 1,
                                "num_requests": 4000,
                                "max_requests": 128,
                            },
                        )
                    finally:
                        peak_rss, delta_rss, rss_samples = (
                            rss_mon.stop() if rss_mon is not None else (None, None, 0)
                        )
                    churn_obs = churn_res.observation
                    if not churn_obs.get("tamper_free", False):
                        tamper_ok = False
                    churn_exact = bool(churn_obs.get("churn_exact_ok", False))
                    # On Linux (/proc available), strictly enforce kernel VmRSS delta cap.
                    # On macOS local dev (no /proc), fall back to ru_maxrss sanity bound.
                    if delta_rss is not None:
                        rss_bounded = delta_rss <= MAX_CHURN_RSS_DELTA_BYTES
                    else:
                        # macOS ru_maxrss is in bytes; baseline Python+torch is ~120-200 MiB, leak adds ~300 MiB
                        ru_bytes = int(churn_obs.get("ru_maxrss", 0))
                        rss_bounded = ru_bytes > 0 and ru_bytes <= 420 * 1024 * 1024
                    hard_gates["memory_churn_bounded"] = churn_exact and rss_bounded
                    report["memory_churn"] = {
                        "churn_exact_ok": churn_exact,
                        "peak_rss_bytes": peak_rss,
                        "delta_rss_bytes": delta_rss,
                        "rss_samples": rss_samples,
                        "ru_maxrss": churn_obs.get("ru_maxrss"),
                        "cap_bytes": MAX_CHURN_RSS_DELTA_BYTES,
                    }
                    rc_check, _out_c, _err_c = cand_check_sess.finish()
                    if rc_check != 0:
                        hard_gates["correctness_and_invariants"] = False
            except Exception as exc:
                report["phase1_error"] = f"{type(exc).__name__}: {exc}"
                _isolate_uids((CANDIDATE_UID,))
                _write_report(report_path, report)
                float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
                return 0
            finally:
                _isolate_uids((CANDIDATE_UID,))

            if not (hard_gates["correctness_and_invariants"] and hard_gates["memory_churn_bounded"] and tamper_ok):
                hard_gates["tamper_free"] = tamper_ok
                _write_report(report_path, report)
                float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
                return 0

            # 3. Phase 2: Dual-Sided Drift-Gated Non-Overlapping Baseline vs Candidate Benchmark
            def _sweep_before_attempt(_attempt: int) -> None:
                _isolate_uids((BASELINE_UID, CANDIDATE_UID))

            def _run_paired_benchmark() -> dict[str, Any]:
                # Fresh cryptographic seeds & salts on every drift-gate attempt.
                warmup_spec = (secrets.randbelow(1 << 30) + 1, secrets.token_hex(16))
                timed_specs = [
                    (secrets.randbelow(1 << 30) + 1, secrets.token_hex(16))
                    for _ in range(TIMED_ROUNDS)
                ]

                def _exec_session(
                    mode: str, snap_dir: Path, uid: int
                ) -> tuple[list[dict[str, Any]], profiler.TimingStats, int, bool]:
                    _isolate_uids((uid,))
                    with ipc_harness.CommitThenRevealSession(
                        staged_worker,
                        snap_dir,
                        init_payload={"mode": mode},
                        python_bin=python_bin,
                        timeout_sec=180.0,
                        unpriv_uid=uid,
                        unpriv_gid=uid,
                        extra_env=worker_env,
                    ) as sess:
                        sess_tamper = bool(sess.ready_metadata.get("tamper_free", False))

                        def _run_one(idx: int) -> dict[str, Any]:
                            seed_i, salt_i = warmup_spec if idx < 0 else timed_specs[idx]
                            res = sess.execute_round(
                                idx,
                                {"task_op": "bench_round", "seed": seed_i, "salt": salt_i},
                            )
                            return res.observation

                        obs_list, stats = profiler.run_timed_rounds(
                            _run_one,
                            rounds=TIMED_ROUNDS,
                            warmup_rounds=WARMUP_ROUNDS,
                        )
                        rc, _so, _se = sess.finish()
                    _isolate_uids((uid,))
                    return obs_list, stats, rc, sess_tamper

                base_obs, base_stats, base_rc, base_tamper = _exec_session(
                    "base", base_snap, BASELINE_UID
                )
                cand_obs, cand_stats, cand_rc, cand_tamper = _exec_session(
                    "candidate", cand_snap, CANDIDATE_UID
                )
                return {
                    "base_obs": base_obs,
                    "base_stats": base_stats,
                    "base_rc": base_rc,
                    "base_tamper": base_tamper,
                    "cand_obs": cand_obs,
                    "cand_stats": cand_stats,
                    "cand_rc": cand_rc,
                    "cand_tamper": cand_tamper,
                }

            try:
                bench_data, drift_report = profiler.measure_with_drift_gate(
                    _run_paired_benchmark,
                    probe_fn=lambda: profiler.default_cpu_baseline_probe(80000),
                    max_drift=MAX_DRIFT,
                    max_retries=2,
                    retry_cooldown_sec=0.1,
                    on_before_attempt=_sweep_before_attempt,
                )
                hard_gates["drift_stable"] = True
            except (profiler.DriftGateError, ipc_harness.IpcHarnessError, profiler.ProfilerError) as exc:
                report["phase2_error"] = f"{type(exc).__name__}: {exc}"
                _write_report(report_path, report)
                float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
                return 0
        finally:
            _isolate_uids((BASELINE_UID, CANDIDATE_UID))
            ipc_harness._chmod_dirs_nofollow(work_root, 0o700)

    # 4. Parent-owned verification of all timed rounds
    base_obs = bench_data["base_obs"]
    cand_obs = bench_data["cand_obs"]
    base_stats: profiler.TimingStats = bench_data["base_stats"]
    cand_stats: profiler.TimingStats = bench_data["cand_stats"]

    parity_ok = len(base_obs) == TIMED_ROUNDS and len(cand_obs) == TIMED_ROUNDS
    all_tamper_free = (
        tamper_ok
        and bool(bench_data["base_tamper"])
        and bool(bench_data["cand_tamper"])
    )
    for b_o, c_o in zip(base_obs, cand_obs):
        if not c_o.get("tamper_free", False) or not b_o.get("tamper_free", False):
            all_tamper_free = False
        if not c_o.get("wire_contract_ok", False):
            parity_ok = False
        if b_o.get("resolved_keys_digest") != c_o.get("resolved_keys_digest"):
            parity_ok = False

    hard_gates["wire_and_result_parity"] = parity_ok
    hard_gates["tamper_free"] = all_tamper_free
    hard_gates["workers_clean_exit"] = (
        bench_data["base_rc"] == 0 and bench_data["cand_rc"] == 0
    )

    if not all(hard_gates.values()):
        report["drift"] = {
            "pre_sec": drift_report.pre_sec,
            "post_sec": drift_report.post_sec,
            "drift_ratio": drift_report.drift_ratio,
        }
        _write_report(report_path, report)
        float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
        return 0

    # 5. Continuous coupled [0, 1] roofline scoring (zero double concavity)
    base_wire_bytes = float(base_obs[0]["wire_bytes"])
    cand_wire_bytes = float(cand_obs[0]["wire_bytes"])
    speedup = base_stats.median_sec / cand_stats.median_sec
    wire_ratio = base_wire_bytes / max(1.0, cand_wire_bytes)

    throughput_axis = float_reward.roofline_log_bounded(
        speedup,
        baseline=1.0,
        ceiling=SPEEDUP_CEILING,
        higher_is_better=True,
        gamma=1.0,
    )
    wire_axis = float_reward.roofline_log_bounded(
        wire_ratio,
        baseline=1.0,
        ceiling=WIRE_RATIO_CEILING,
        higher_is_better=True,
        gamma=1.0,
    )
    coupled_score = float_reward.coupled_min_floor_score(
        {
            "throughput_roofline": throughput_axis,
            "wire_payload_roofline": wire_axis,
        },
        weights={
            "throughput_roofline": 0.50,
            "wire_payload_roofline": 0.50,
        },
        floor_power=1.0,
    )
    rounded_score = round(coupled_score, 6)
    rubric = {"coupled_wire_throughput_efficiency": rounded_score}

    published = float_reward.write_rubric_reward_atomic(
        reward_txt,
        rubric,
        reward=rounded_score,
        hard_gates=hard_gates,
        also_write_json=True,
    )

    report.update(
        {
            "reward": published,
            "rubric": rubric,
            "metrics": {
                "base_median_sec": round(base_stats.median_sec, 6),
                "cand_median_sec": round(cand_stats.median_sec, 6),
                "base_cv": round(base_stats.cv, 4),
                "cand_cv": round(cand_stats.cv, 4),
                "speedup": round(speedup, 4),
                "base_wire_bytes": int(base_wire_bytes),
                "cand_wire_bytes": int(cand_wire_bytes),
                "wire_ratio": round(wire_ratio, 4),
                "throughput_axis": round(float(throughput_axis), 6),
                "wire_axis": round(float(wire_axis), 6),
            },
            "drift": {
                "pre_sec": round(drift_report.pre_sec, 6),
                "post_sec": round(drift_report.post_sec, 6),
                "drift_ratio": round(drift_report.drift_ratio, 4),
                "attempts": drift_report.attempts,
            },
        }
    )
    _write_report(report_path, report)
    print(
        f"SUMMARY: reward={published:.6f} | speedup={speedup:.2f}x "
        f"(base={base_stats.median_sec*1000:.1f}ms cand={cand_stats.median_sec*1000:.1f}ms) | "
        f"wire_ratio={wire_ratio:.2f}x ({int(base_wire_bytes)}B -> {int(cand_wire_bytes)}B) | "
        f"drift={drift_report.drift_ratio:.2%}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify v2 root grader for LMCache MP chunk hashes")
    parser.add_argument("--repo", type=Path, default=Path("/workspace/LMCache"))
    parser.add_argument("--baseline-repo", type=Path, default=Path("/opt/lmcache-orig"))
    parser.add_argument("--reward-txt", type=Path, default=Path("/logs/verifier/reward.txt"))
    parser.add_argument("--report", type=Path, default=Path("/logs/verifier/report.json"))
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    args = parser.parse_args()
    try:
        return grade(
            args.repo,
            args.baseline_repo,
            args.reward_txt,
            args.report,
            python_bin=args.python_bin,
        )
    except Exception:
        traceback.print_exc()
        float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, also_write_json=True, rubric=None
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
