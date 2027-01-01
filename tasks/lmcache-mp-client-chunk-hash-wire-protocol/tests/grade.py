#!/usr/bin/env python3
"""Trusted root-parent Verify v2 grader for lmcache-mp-client-chunk-hash-wire-protocol.

Security & measurement contract:
- Never imports candidate `lmcache` code in the root parent process.
- Full-tree `O_NOFOLLOW` scan on the candidate workspace rejecting planted symlinks
  (enforcing exact `os.readlink` target equality on allowlisted upstream symlinks)
  and special files.
- Builds pristine root-owned read-only baseline (`/opt/lmcache-orig`) and candidate
  snapshots (preserving pristine compiled `lmcache_native*.so` and `_proto_gen/*_pb2.py`).
- Stages ONLY `worker.py` and `ipc_harness.py` into a root-owned `0555` staging dir
  so `/tests` remains strictly `0700` root-only.
- Runs strictly non-overlapping `uid=65533` (baseline) vs `uid=65534` (candidate)
  `CommitThenRevealSession` workers with `phase_isolator.isolate_phase` barriers.
- In Phase 1, computes authoritative ground-truth salted digests in the pristine
  baseline-only worker (`uid=65533`), collects raw observations/digests/exception
  names from the candidate worker (`uid=65534`), and computes EVERY correctness
  and churn verdict strictly inside this trusted parent process.
- Polls kernel `/proc/<pid>/status` (`VmRSS`) in the trusted parent during the
  high-cardinality churn phase to enforce a hard bounded-memory LRU gate.
- In Phase 2, sits across an OS-boundary ZMQ `ipc://` wire socket to measure exact
  raw `wire_bytes`, decode/validate msgpack wire contracts as plain dicts without
  importing candidate code, and cross-check every candidate wire chunk hash,
  resolved `ObjectKey`, and `Session` digest against the pristine baseline worker.
- Brackets multi-round (`>= 5`) parent-timed benchmarking with a dual-sided pre/post
  hardware drift gate (`profiler.measure_with_drift_gate`) and fresh cryptographic
  per-round seeds, salts, and randomized `model_name`s.
- Publishes atomic mode-0644 `reward.txt`, `reward.json`, and `rubric.json` using
  anti-double-concave `roofline_log_bounded` + `coupled_min_floor_score` with
  `SPEEDUP_CEILING = 4.0` and `WIRE_RATIO_CEILING = 32.0`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
import statistics
import sys
import tempfile
import threading
import traceback
from typing import Any

import msgspec
import zmq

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

CHUNK_SIZE = 256
WORLD_SIZE = 4
WARMUP_ROUNDS = 1
TIMED_ROUNDS = 5
WORKLOAD_SCALE = 5
MAX_DRIFT = 0.25
# Hard kernel RSS delta cap during 4,000-request churn with max_requests=128 (~10 MiB bounded vs ~280 MiB leaked)
MAX_CHURN_RSS_DELTA_BYTES = 96 * 1024 * 1024

# Physically grounded bounded roofline anchors (zero double concavity with coupled_min_floor_score):
# - Throughput speedup: 1.05x (5% noise dead-zone) -> 4.0x (SPEEDUP_CEILING, shared-prefix + incremental BLAKE3 ceiling)
# - Wire payload reduction: 1.0x (baseline token_bytes) -> 32.0x (WIRE_RATIO_CEILING, 4*256 token bytes / 32-byte BLAKE3 digest)
SPEEDUP_FLOOR = 1.05
SPEEDUP_CEILING = 4.0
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

# Exact upstream symlinks and targets present in LMCache at base commit 5531040e89ca.
UPSTREAM_ALLOWED_SYMLINKS: dict[str, str] = {
    "CLAUDE.md": "AGENTS.md",
    ".agents/skills": "../.claude/skills",
    "lmcache/v1/distributed/bitmap_ops/README.md": "../../../../docs/design/v1/distributed/bitmap_ops/README.md",
    "docs/design/v1/mp_observability/README.md": "../../../../lmcache/v1/mp_observability/README.md",
    "docs/design/tools/transfer_channel_benchmark/README.md": "../../../../lmcache/tools/transfer_channel_benchmark/README.md",
    "docs/design/tools/controller_benchmark/README.md": "../../../../lmcache/tools/controller_benchmark/README.md",
    "docs/design/usage_telemetry/README.md": "../../../lmcache/usage_telemetry/README.md",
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
    """Reject planted symlinks (verifying exact readlink targets) and special files."""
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
                if rel in UPSTREAM_ALLOWED_SYMLINKS and target == UPSTREAM_ALLOWED_SYMLINKS[rel]:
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
    allowed_pkg_symlink_target = UPSTREAM_ALLOWED_SYMLINKS[
        "lmcache/v1/distributed/bitmap_ops/README.md"
    ]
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
                if (
                    rel == "v1/distributed/bitmap_ops/README.md"
                    and os.readlink(fp) == allowed_pkg_symlink_target
                ):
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


class _ParentWireVerifier:
    """Trusted parent-owned ZMQ REP wire tap measuring bytes & validating msgpack contracts.

    Runs strictly in the trusted root parent without importing any candidate code.
    Every serialized `IPCCacheServerKey` frame crosses an OS-boundary `ipc://` socket
    from the unprivileged worker (`uid=65533` or `uid=65534`) to this thread, which
    accounts exact raw `wire_bytes`, validates wire contract invariants on the decoded
    msgpack map, and accumulates salted SHA-256 transcripts over wire metadata and
    candidate `chunk_hashes` payloads.
    """

    def __init__(self, sock_path: Path, *, allow_uid: int) -> None:
        self._sock_path = sock_path
        self.endpoint = f"ipc://{sock_path}"
        self._zctx = zmq.Context()
        self._rep = self._zctx.socket(zmq.PAIR)
        self._rep.setsockopt(zmq.LINGER, 0)
        self._rep.setsockopt(zmq.SNDHWM, 0)
        self._rep.setsockopt(zmq.RCVHWM, 0)
        self._rep.bind(self.endpoint)
        if os.geteuid() == 0:
            os.chown(sock_path, allow_uid, allow_uid)
            os.chmod(sock_path, 0o600)
        else:
            os.chmod(sock_path, 0o600)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._is_cand = False
        self._expected_model = ""
        self._wire_bytes = 0
        self._frame_count = 0
        self._wire_contract_ok = True
        self._contract_error: str | None = None
        self._meta_h = hashlib.sha256()
        self._hashes_h = hashlib.sha256()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def begin_round(self, *, model_name: str, salt: str, is_candidate: bool) -> None:
        with self._lock:
            self._is_cand = is_candidate
            self._expected_model = model_name
            self._wire_bytes = 0
            self._frame_count = 0
            self._wire_contract_ok = True
            self._contract_error = None
            self._meta_h = hashlib.sha256(f"{salt}|wire_meta|".encode("utf-8"))
            self._hashes_h = hashlib.sha256(f"{salt}|wire_hashes|".encode("utf-8"))

    def finish_round(self) -> dict[str, Any]:
        with self._lock:
            return {
                "wire_bytes": int(self._wire_bytes),
                "frame_count": int(self._frame_count),
                "wire_contract_ok": bool(self._wire_contract_ok and self._frame_count > 0),
                "contract_error": self._contract_error,
                "wire_meta_digest": self._meta_h.hexdigest(),
                "wire_hashes_digest": self._hashes_h.hexdigest(),
            }

    def _inspect_frame_locked(self, raw: bytes) -> None:
        self._wire_bytes += len(raw)
        self._frame_count += 1
        try:
            msg = msgspec.msgpack.decode(raw)
        except Exception as exc:
            self._wire_contract_ok = False
            self._contract_error = f"msgpack decode failed: {exc}"
            return
        if not isinstance(msg, dict):
            self._wire_contract_ok = False
            self._contract_error = f"expected dict wire frame, got {type(msg).__name__}"
            return

        model_name = msg.get("model_name")
        world_size = msg.get("world_size")
        worker_id = msg.get("worker_id")
        start = msg.get("start")
        end = msg.get("end")
        request_id = msg.get("request_id")
        token_bytes = msg.get("token_bytes")
        chunk_hashes = msg.get("chunk_hashes", b"")

        if (
            model_name != self._expected_model
            or world_size != WORLD_SIZE
            or not isinstance(start, int)
            or not isinstance(end, int)
            or end < CHUNK_SIZE
            or not isinstance(request_id, str)
        ):
            self._wire_contract_ok = False
            self._contract_error = (
                f"invalid wire header: model={model_name!r} ws={world_size!r} "
                f"start={start!r} end={end!r}"
            )
            return

        self._meta_h.update(
            f"{self._frame_count}|{model_name}|{world_size}|{worker_id}|{start}|{end}|{request_id}\n".encode(
                "utf-8"
            )
        )

        if self._is_cand:
            expected_len = (end // CHUNK_SIZE) * 32
            if (
                token_bytes != b""
                or not isinstance(chunk_hashes, bytes)
                or len(chunk_hashes) != expected_len
                or expected_len <= 0
            ):
                self._wire_contract_ok = False
                self._contract_error = (
                    f"candidate wire contract violation: token_bytes_len={len(token_bytes) if isinstance(token_bytes, bytes) else -1} "
                    f"chunk_hashes_len={len(chunk_hashes) if isinstance(chunk_hashes, bytes) else -1} "
                    f"expected={expected_len}"
                )
                return
            self._hashes_h.update(
                f"{self._frame_count}|{worker_id}|{start}|{end}|{request_id}|".encode(
                    "utf-8"
                )
            )
            self._hashes_h.update(chunk_hashes)
        else:
            if (
                not isinstance(token_bytes, bytes)
                or len(token_bytes) == 0
                or len(token_bytes) % 4 != 0
                or chunk_hashes != b""
            ):
                self._wire_contract_ok = False
                self._contract_error = "baseline wire contract violation"

    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self._rep, zmq.POLLIN)
        while not self._stop.is_set():
            events = dict(poller.poll(50))
            if self._rep not in events:
                continue
            while True:
                try:
                    parts = self._rep.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                except zmq.ZMQError:
                    return
                if len(parts) != 2:
                    with self._lock:
                        self._wire_contract_ok = False
                        self._contract_error = f"unexpected multipart frame len={len(parts)}"
                    continue
                tag, raw = parts
                if tag == b"F":
                    with self._lock:
                        self._inspect_frame_locked(raw)
                elif tag == b"E":
                    try:
                        self._rep.send(b"\x01")
                    except zmq.ZMQError:
                        return
                else:
                    with self._lock:
                        self._wire_contract_ok = False
                        self._contract_error = f"unknown wire tag: {tag!r}"

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)
        self._rep.close()
        self._zctx.term()
        try:
            self._sock_path.unlink()
        except FileNotFoundError:
            pass


def _evaluate_phase1_checks(
    ref: dict[str, Any], cand: dict[str, Any]
) -> dict[str, bool]:
    """Compute ALL Phase 1 boolean verdicts strictly in trusted parent against baseline ref."""
    small_chunk = 16
    h9 = ref.get("hashes_9_digest")
    legacy_tb = ref.get("legacy_token_bytes_digest")
    div_h = ref.get("div_hashes_digest")

    checks: dict[str, bool] = {
        "chunk_hash_bytes_32": cand.get("chunk_hash_bytes") == 32,
        "reexport_identity": (
            cand.get("reexport_same") is True
            and cand.get("got_full_digest") == h9
            and cand.get("got_client_fn_digest") == h9
        ),
        "lmcache_chunk_hashes_parity": (
            cand.get("got_full_digest") == h9
            and cand.get("head_tail_digest") == h9
            and cand.get("short_out_len") == 0
            and cand.get("err_chunk_zero") == "ValueError"
            and cand.get("err_chunk_neg") == "ValueError"
        ),
        "key_mutual_exclusion": cand.get("err_both") == "ValueError",
        "key_hash_length_alignment": (
            cand.get("err_len_31") == "ValueError"
            and cand.get("err_len_33") == "ValueError"
        ),
        "key_properties_and_unfull": (
            cand.get("key_h_token_bytes_len") == 0
            and cand.get("key_h_num_tokens") == 9 * small_chunk
            and cand.get("key_h_split_digest") == h9
            and cand.get("key_h_no_wid_hashes_digest") == h9
            and cand.get("key_h_no_wid_worker_id") is None
            and cand.get("key_h_unaligned_has_unfull") is False
            and cand.get("decoded_legacy_chunk_hashes_len") == 0
            and cand.get("decoded_legacy_num_tokens") == small_chunk
        ),
        "key_hash_count_validation": (
            cand.get("err_count_ok_aligned") == "NONE"
            and cand.get("err_count_ok_unaligned") == "NONE"
            and cand.get("err_count_short") == "ValueError"
            and cand.get("err_count_long") == "ValueError"
        ),
        "chunk_hash_cache_behavior": (
            cand.get("cache_trace_digest") == ref.get("cache_trace_digest")
        ),
        "reject_non_blake3_server": (
            cand.get("err_builtin_client") == "ValueError"
            and cand.get("err_builtin_sess") == "ValueError"
        ),
        "session_parity_and_bounds": (
            cand.get("session_hash_trace_digest") == ref.get("session_trace_digest")
            and cand.get("session_mix_digest") == h9
            and cand.get("err_sess_oob") == "ValueError"
        ),
        "server_resolution_parity": (
            int(ref.get("objs_all_count", 0)) > 0
            and cand.get("objs_all_count") == ref.get("objs_all_count")
            and cand.get("objs_all_digest") == ref.get("objs_all_digest")
            and cand.get("objs_hit_digest") == ref.get("objs_hit_digest")
            and cand.get("worker_objs_digest") == ref.get("worker_objs_digest")
            and cand.get("obj_types_ok") is True
            and cand.get("lookup_status") == ref.get("lookup_status")
            and cand.get("unfull_status") == 0
        ),
        "server_hash_count_enforcement": (
            cand.get("err_unreg_check") == "NONE"
            and cand.get("err_srv_check") == "ValueError"
            and cand.get("err_srv_lookup") == "ValueError"
            and cand.get("err_srv_free") == "ValueError"
            and cand.get("err_srv_resolve") == "ValueError"
        ),
        "reject_mp_tokens_subscribers": (
            cand.get("err_mp_tok_allowed") == "NONE"
            and cand.get("err_mp_check") == "ValueError"
            and cand.get("err_mp_lookup") == "ValueError"
            and cand.get("err_mp_resolve") == "ValueError"
        ),
        "atom_legacy_and_optin_guard": (
            cand.get("atom_sched_accepts") is True
            and cand.get("atom_worker_accepts") is True
            and cand.get("def_sched_chunk_hashes_len") == 0
            and cand.get("def_sched_token_bytes_digest") == legacy_tb
            and cand.get("def_worker_chunk_hashes_len") == 0
            and cand.get("def_worker_token_bytes_digest") == legacy_tb
            and cand.get("err_def_sched_caller") == "ValueError"
            and cand.get("err_def_sched_empty") == "ValueError"
            and cand.get("err_def_sched_free") == "ValueError"
            and cand.get("err_def_worker_store") == "ValueError"
            and cand.get("err_def_worker_retrieve") == "ValueError"
        ),
        "atom_optin_and_caller_hashes": (
            cand.get("opt_sched_tok_eq_caller") is True
            and cand.get("opt_sched_token_bytes_len") == 0
            and cand.get("opt_sched_hashes_digest") == h9
            and cand.get("opt_sched_end") == 9 * small_chunk
            and cand.get("opt_free1_hashes_digest") == h9
            and cand.get("opt_freediv_hashes_digest") == div_h
            and cand.get("opt_worker_store_eq_caller") is True
            and cand.get("opt_worker_store_hashes_digest") == h9
            and cand.get("opt_worker_retrieve_hashes_digest") == h9
            and cand.get("err_opt_sched_bad_len") == "ValueError"
            and cand.get("err_opt_sched_bad_cnt") == "ValueError"
            and cand.get("err_opt_worker_store_bad") == "ValueError"
            and cand.get("err_opt_worker_retrieve_bad") == "ValueError"
        ),
    }
    return checks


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

    with tempfile.TemporaryDirectory(prefix="v2-lmc-") as work_tmp:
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

            # 2. Phase 1: Pristine Baseline Reference (UID 65533) -> Candidate Raw Observations (UID 65534)
            corr_seed = secrets.randbelow(1 << 30) + 1
            corr_salt = secrets.token_hex(16)
            corr_model_name = f"model-{secrets.token_hex(6)}"
            churn_seed = secrets.randbelow(1 << 30) + 1
            churn_salt = secrets.token_hex(16)
            churn_num_requests = 4000
            churn_max_requests = 128

            tamper_ok = True
            _isolate_uids((BASELINE_UID, CANDIDATE_UID))
            try:
                with ipc_harness.CommitThenRevealSession(
                    staged_worker,
                    base_snap,
                    init_payload={"mode": "base"},
                    python_bin=python_bin,
                    timeout_sec=120.0,
                    unpriv_uid=BASELINE_UID,
                    unpriv_gid=BASELINE_UID,
                    extra_env=worker_env,
                ) as base_ref_sess:
                    if not base_ref_sess.ready_metadata.get("tamper_free", False):
                        tamper_ok = False
                    ref_res = base_ref_sess.execute_round(
                        0,
                        {
                            "task_op": "phase1_reference",
                            "corr_seed": corr_seed,
                            "corr_salt": corr_salt,
                            "model_name": corr_model_name,
                            "churn_seed": churn_seed,
                            "churn_salt": churn_salt,
                            "num_requests": churn_num_requests,
                        },
                    )
                    ref_obs = ref_res.observation
                    if not ref_obs.get("tamper_free", False) or not ref_obs.get("ref_types_ok", False):
                        tamper_ok = False
                    rc_ref, _ro, _re = base_ref_sess.finish()
                    if rc_ref != 0:
                        raise RuntimeError(f"baseline Phase 1 reference exited rc={rc_ref}")
            except Exception as exc:
                report["phase1_ref_error"] = f"{type(exc).__name__}: {exc}"
                _isolate_uids((BASELINE_UID,))
                _write_report(report_path, report)
                float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
                return 0
            finally:
                _isolate_uids((BASELINE_UID,))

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
                    corr_res = cand_check_sess.execute_round(
                        0,
                        {
                            "task_op": "phase1_candidate",
                            "seed": corr_seed,
                            "salt": corr_salt,
                            "model_name": corr_model_name,
                        },
                    )
                    corr_obs = corr_res.observation
                    if not corr_obs.get("tamper_free", False):
                        tamper_ok = False
                    checks_map = _evaluate_phase1_checks(ref_obs, corr_obs)
                    all_checks_ok = all(
                        bool(checks_map.get(k, False)) for k in REQUIRED_CORRECTNESS_CHECKS
                    )
                    hard_gates["correctness_and_invariants"] = all_checks_ok
                    report["correctness_checks"] = checks_map

                    # Memory churn with parent-owned /proc VmRSS monitoring & parent digest verification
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
                                "seed": churn_seed,
                                "salt": churn_salt,
                                "num_requests": churn_num_requests,
                                "max_requests": churn_max_requests,
                            },
                        )
                    finally:
                        peak_rss, delta_rss, rss_samples = (
                            rss_mon.stop() if rss_mon is not None else (None, None, 0)
                        )
                    churn_obs = churn_res.observation
                    if not churn_obs.get("tamper_free", False):
                        tamper_ok = False
                    churn_exact = (
                        churn_obs.get("churn_trace_digest") == ref_obs.get("churn_trace_digest")
                        and churn_obs.get("num_chunks_checked") == 1024
                    )
                    # On Linux (/proc available), strictly enforce kernel VmRSS delta cap.
                    # On macOS local dev (no /proc), fall back to ru_maxrss sanity bound.
                    if delta_rss is not None:
                        rss_bounded = delta_rss <= MAX_CHURN_RSS_DELTA_BYTES
                    else:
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

            # 3. Phase 2: Dual-Sided Drift-Gated Non-Overlapping Benchmark with Parent Wire Tap
            def _sweep_before_attempt(_attempt: int) -> None:
                _isolate_uids((BASELINE_UID, CANDIDATE_UID))

            def _run_paired_benchmark() -> dict[str, Any]:
                # Fresh cryptographic seeds, salts, and randomized model_names on every attempt & round.
                warmup_spec = (
                    secrets.randbelow(1 << 30) + 1,
                    secrets.token_hex(16),
                    f"model-{secrets.token_hex(6)}",
                )
                timed_specs = [
                    (
                        secrets.randbelow(1 << 30) + 1,
                        secrets.token_hex(16),
                        f"model-{secrets.token_hex(6)}",
                    )
                    for _ in range(TIMED_ROUNDS)
                ]

                def _exec_session(
                    mode: str, snap_dir: Path, uid: int
                ) -> tuple[
                    list[dict[str, Any]],
                    list[dict[str, Any]],
                    profiler.TimingStats,
                    int,
                    bool,
                ]:
                    _isolate_uids((uid,))
                    sock_path = work_root / f"w-{mode}-{secrets.token_hex(4)}.sock"
                    wire_tap = _ParentWireVerifier(sock_path, allow_uid=uid)
                    timed_wire_records: list[dict[str, Any]] = []
                    try:
                        with ipc_harness.CommitThenRevealSession(
                            staged_worker,
                            snap_dir,
                            init_payload={
                                "mode": mode,
                                "wire_endpoint": wire_tap.endpoint,
                            },
                            python_bin=python_bin,
                            timeout_sec=240.0,
                            unpriv_uid=uid,
                            unpriv_gid=uid,
                            extra_env=worker_env,
                        ) as sess:
                            sess_tamper = bool(sess.ready_metadata.get("tamper_free", False))

                            def _run_one(idx: int) -> dict[str, Any]:
                                seed_i, salt_i, model_i = (
                                    warmup_spec if idx < 0 else timed_specs[idx]
                                )
                                wire_tap.begin_round(
                                    model_name=model_i,
                                    salt=salt_i,
                                    is_candidate=(mode == "candidate"),
                                )
                                res = sess.execute_round(
                                    idx,
                                    {
                                        "task_op": "bench_round",
                                        "seed": seed_i,
                                        "salt": salt_i,
                                        "model_name": model_i,
                                        "workload_scale": WORKLOAD_SCALE,
                                    },
                                )
                                wire_rec = wire_tap.finish_round()
                                if idx >= 0:
                                    timed_wire_records.append(wire_rec)
                                return res.observation

                            obs_list, stats = profiler.run_timed_rounds(
                                _run_one,
                                rounds=TIMED_ROUNDS,
                                warmup_rounds=WARMUP_ROUNDS,
                            )
                            rc, _so, _se = sess.finish()
                    finally:
                        wire_tap.close()
                        _isolate_uids((uid,))
                    return obs_list, timed_wire_records, stats, rc, sess_tamper

                base_obs, base_wire, base_stats, base_rc, base_tamper = _exec_session(
                    "base", base_snap, BASELINE_UID
                )
                cand_obs, cand_wire, cand_stats, cand_rc, cand_tamper = _exec_session(
                    "candidate", cand_snap, CANDIDATE_UID
                )
                return {
                    "base_obs": base_obs,
                    "base_wire": base_wire,
                    "base_stats": base_stats,
                    "base_rc": base_rc,
                    "base_tamper": base_tamper,
                    "cand_obs": cand_obs,
                    "cand_wire": cand_wire,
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

    # 4. Parent-owned verification of all timed rounds (wire bytes, contracts, wire hashes, ObjectKeys, Sessions)
    base_obs = bench_data["base_obs"]
    cand_obs = bench_data["cand_obs"]
    base_wire = bench_data["base_wire"]
    cand_wire = bench_data["cand_wire"]
    base_stats: profiler.TimingStats = bench_data["base_stats"]
    cand_stats: profiler.TimingStats = bench_data["cand_stats"]

    parity_ok = (
        len(base_obs) == TIMED_ROUNDS
        and len(cand_obs) == TIMED_ROUNDS
        and len(base_wire) == TIMED_ROUNDS
        and len(cand_wire) == TIMED_ROUNDS
    )
    all_tamper_free = (
        tamper_ok
        and bool(bench_data["base_tamper"])
        and bool(bench_data["cand_tamper"])
    )
    parity_failures: list[str] = []
    for r_idx, (b_o, c_o, b_w, c_w) in enumerate(
        zip(base_obs, cand_obs, base_wire, cand_wire)
    ):
        if not c_o.get("tamper_free", False) or not b_o.get("tamper_free", False):
            all_tamper_free = False
        if not b_w.get("wire_contract_ok", False):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:base_wire:{b_w.get('contract_error')}")
        if not c_w.get("wire_contract_ok", False):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:cand_wire:{c_w.get('contract_error')}")
        if b_w.get("frame_count", 0) <= 0 or b_w.get("frame_count") != c_w.get("frame_count"):
            parity_ok = False
            parity_failures.append(
                f"r{r_idx}:frame_count:{b_w.get('frame_count')}!={c_w.get('frame_count')}"
            )
        if b_w.get("wire_meta_digest") != c_w.get("wire_meta_digest"):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:wire_meta_digest_mismatch")
        if c_w.get("wire_hashes_digest") != b_o.get("expected_wire_hashes_digest"):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:wire_hashes_digest_mismatch")
        if b_o.get("resolved_keys_digest") != c_o.get("resolved_keys_digest"):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:resolved_keys_digest_mismatch")
        if b_o.get("session_hashes_digest") != c_o.get("session_hashes_digest"):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:session_hashes_digest_mismatch")
        if not b_o.get("obj_types_ok", False) or not c_o.get("obj_types_ok", False):
            parity_ok = False
            parity_failures.append(f"r{r_idx}:object_key_type_mismatch")
        if (
            int(b_o.get("lookup_ok_count", 0)) <= 0
            or b_o.get("lookup_ok_count") != c_o.get("lookup_ok_count")
        ):
            parity_ok = False
            parity_failures.append(
                f"r{r_idx}:lookup_ok_count:{b_o.get('lookup_ok_count')}!={c_o.get('lookup_ok_count')}"
            )

    hard_gates["wire_and_result_parity"] = parity_ok
    hard_gates["tamper_free"] = all_tamper_free
    hard_gates["workers_clean_exit"] = (
        bench_data["base_rc"] == 0 and bench_data["cand_rc"] == 0
    )

    if not all(hard_gates.values()):
        report["parity_failures"] = parity_failures
        report["drift"] = {
            "pre_sec": drift_report.pre_sec,
            "post_sec": drift_report.post_sec,
            "drift_ratio": drift_report.drift_ratio,
        }
        _write_report(report_path, report)
        float_reward.publish_gated_reward(reward_txt, hard_gates=hard_gates, score=0.0)
        return 0

    # 5. Continuous coupled [0, 1] roofline scoring using parent-measured ZMQ wire bytes
    base_wire_bytes = float(statistics.median(w["wire_bytes"] for w in base_wire))
    cand_wire_bytes = float(statistics.median(w["wire_bytes"] for w in cand_wire))
    speedup = base_stats.median_sec / cand_stats.median_sec
    wire_ratio = base_wire_bytes / max(1.0, cand_wire_bytes)

    throughput_axis = float_reward.roofline_log_bounded(
        speedup,
        baseline=SPEEDUP_FLOOR,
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
                "wire_frames_per_round": int(cand_wire[0]["frame_count"]),
                "throughput_axis": round(float(throughput_axis), 6),
                "wire_axis": round(float(wire_axis), 6),
                "speedup_ceiling": SPEEDUP_CEILING,
                "wire_ratio_ceiling": WIRE_RATIO_CEILING,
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
        f"(base={base_stats.median_sec*1000:.1f}ms cand={cand_stats.median_sec*1000:.1f}ms, "
        f"cv={base_stats.cv:.3f}/{cand_stats.cv:.3f}) | "
        f"wire_ratio={wire_ratio:.2f}x ({int(base_wire_bytes)}B -> {int(cand_wire_bytes)}B, "
        f"{int(cand_wire[0]['frame_count'])} frames) | "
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
