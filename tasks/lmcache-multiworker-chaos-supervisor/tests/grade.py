#!/usr/bin/env python3
"""Trusted root verifier for lmcache-multiworker-chaos-supervisor.

Runs the candidate cluster strictly as an unprivileged user (uid=65534) against
a root-owned read-only snapshot of /workspace/lmcache. Uses ZERO candidate-
reported metrics or counters: all throughput, latency, byte-exact random KV
payload integrity, /proc OS worker discovery, mapped L1 POSIX SHM verification,
SIGSTOP liveness binding, mixed store+fetch SIGKILL failover MTTR, L2 disk
persistence/occupancy/anti-evasion auditing, and full uid=65534 process/SHM
leak checks are measured directly in this trusted root verifier. Hardware
baseline probes run strictly while zero candidate processes exist.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pwd
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any

import aiohttp
import msgspec

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from float_reward import write_float_reward_atomic  # noqa: E402
from verifier_lib import (  # noqa: E402
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
)

CHUNK_BYTES = 65536  # (2, 16, 8, 128) bfloat16 KV chunk
NOBODY_UID = 65534
NOBODY_GID = 65534

# Hard-gate SLA thresholds.
MAX_BOOT_TIMEOUT_SEC = 20.0
MAX_CHAOS_MTTR_SEC = 8.0
MIN_RECOVERY_HIT_RATE = 0.90
MIN_SUSTAINED_RPS = 20.0
NUM_WORKERS = 3
L1_MB_PER_WORKER = 8
L1_MIN_SHM_BYTES = L1_MB_PER_WORKER * 1024 * 1024
L2_BUDGET_MB = 24
L2_MIN_SOAK_BYTES = 14 * 1024 * 1024  # >= 50% of 28 MiB cap / 58% of 24 MiB budget
L2_MAX_BYTES_ALLOWED = 28 * 1024 * 1024  # 24 MiB budget + 4 MiB trailer/flush headroom
MAX_OFF_L2_BYTES = 2 * 1024 * 1024
MAX_OFF_L2_TEARDOWN_BYTES = 512 * 1024
PERF_ROUNDS = 8
PERF_OPS_PER_ROUND = 288
PERF_LOAD_PROCS = 2
PERF_CONCURRENCY_PER_PROC = 6

# Continuous roofline anchors (calibrated against un-bottlenecked
# multi-process aiohttp+msgspec client; measured no-op bound ~3,975 RPS / 4.0 ms P99
# on both 4-vCPU and 8-vCPU Docker).
REF_BASELINE_OPS_PER_SEC = 28000.0
RPS_FLOOR = 80.0
RPS_CEIL = 5200.0
MTTR_WORST_SEC = 3.5
MTTR_BEST_SEC = 0.008
P99_WORST_MS = 160.0
P99_BEST_MS = 2.5

TEMP_MARKERS = (
    ".tmp",
    ".part",
    ".partial",
    ".incomplete",
    ".writing",
    ".staging",
    ".new",
    ".swp",
)
ALLOWED_SMALL_META_SUFFIXES = (".lock", ".json", ".db", ".sqlite", ".meta", ".idx")

# Populated in main() BEFORE forking perf_pool so load-generator workers inherit
# cryptographic random payloads via copy-on-write with zero pipe pickling overhead.
_PERF_B64_MAP: dict[str, str] = {}
_PERF_RAW_MAP: dict[str, bytes] = {}
_PERF_MODEL_NAME: str = "llama-8b-kv"
_PERF_SALT: str = ""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_is_free(port: int) -> bool:
    """Return True iff no socket is in TCP_LISTEN (0A) on loopback:port."""
    hex_port = f"{port:04X}"
    for proc_tcp in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = proc_tcp.read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) >= 4 and fields[3] == "0A" and fields[1].endswith(f":{hex_port}"):
                return False
    return True


def _read_cgroup_throttled_usec() -> int:
    for path in (Path("/sys/fs/cgroup/cpu.stat"), Path("/sys/fs/cgroup/cpu/cpu.stat")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] in ("throttled_usec", "throttled_time"):
                    val = int(parts[1])
                    return val // 1000 if parts[0] == "throttled_time" else val
        except OSError:
            continue
    return 0


def _baseline_worker(_idx: int) -> float:
    payload = os.urandom(CHUNK_BYTES)
    b64 = base64.b64encode(payload).decode("ascii")
    doc = {"chunks": [{"chunk_id": "a" * 64, "found": True, "payload_b64": b64}]}
    ops = 96
    t0 = time.perf_counter()
    for _ in range(ops):
        enc = msgspec.json.encode(doc)
        dec = msgspec.json.decode(enc)
        _ = hashlib.sha256(dec["chunks"][0]["payload_b64"].encode("ascii")).digest()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return ops / elapsed


def _measure_uncontended_host_baseline(pool: mp.pool.Pool) -> float:
    """Measure uncontended 4-process parallel CPU/JSON/SHA-256 baseline while no candidate runs."""
    samples: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        pool.map(_baseline_worker, [0, 1, 2, 3])
        elapsed = max(time.perf_counter() - t0, 1e-6)
        samples.append((4 * 96) / elapsed)
    return statistics.median(samples)


def _proc_entries_for_uid(target_uid: int) -> list[dict[str, Any]]:
    """Enumerate ALL /proc processes and threads owned by target_uid (catches setsid/double-fork)."""
    entries: list[dict[str, Any]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            st = entry.stat()
            if st.st_uid != target_uid:
                continue
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            state = fields[0] if fields else "?"
            ppid = int(fields[1]) if len(fields) > 1 else -1
            cmdline = (
                (entry / "cmdline")
                .read_bytes()
                .replace(b"\x00", b" ")
                .decode("utf-8", errors="ignore")
                .strip()
            )
            zombie_tasks = 0
            task_dir = entry / "task"
            if task_dir.is_dir():
                for tid_dir in task_dir.iterdir():
                    if not tid_dir.name.isdigit():
                        continue
                    try:
                        tstat = (tid_dir / "stat").read_text(encoding="utf-8", errors="ignore")
                        trp = tstat.rfind(")")
                        if trp >= 0:
                            tfields = tstat[trp + 2 :].split()
                            if tfields and tfields[0] == "Z":
                                zombie_tasks += 1
                    except OSError:
                        pass
            entries.append(
                {
                    "pid": pid,
                    "ppid": ppid,
                    "state": state,
                    "zombie_tasks": zombie_tasks,
                    "cmdline": cmdline,
                }
            )
        except OSError:
            continue
    return entries


def _pid_state(pid: int) -> str | None:
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    rparen = stat_text.rfind(")")
    if rparen < 0:
        return None
    fields = stat_text[rparen + 2 :].split()
    return fields[0] if fields else None


def _count_listening_sockets_for_uid(target_uid: int) -> int:
    """Count kernel TCP_LISTEN (0A) sockets owned by target_uid from /proc/net/tcp*."""
    uid_str = str(target_uid)
    count = 0
    for proc_tcp in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = proc_tcp.read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) >= 10 and fields[3] == "0A" and fields[7] == uid_str:
                count += 1
    return count


def _discover_live_non_coord_pids(coord_pid: int) -> list[int]:
    """Return all live non-zombie uid=NOBODY_UID processes other than coord_pid."""
    pids: list[int] = []
    for p in _proc_entries_for_uid(NOBODY_UID):
        pid = p["pid"]
        if pid == coord_pid or pid <= 1:
            continue
        if p["state"] == "Z" or p["zombie_tasks"] > 0:
            continue
        if "resource_tracker" in p["cmdline"]:
            continue
        pids.append(pid)
    return sorted(pids)


def _mapped_shm_names_by_pid(pids: list[int]) -> dict[int, set[str]]:
    """Read /proc/<pid>/maps as NOBODY_UID via a short-lived forked reader.

    Under Docker's default seccomp/AppArmor without CAP_SYS_PTRACE, root cannot
    read /proc/<pid>/maps of a setpriv-dropped NOBODY_UID process, whereas a
    same-UID (NOBODY_UID) reader can inspect /proc/<pid>/maps cleanly in <1 ms.
    """
    if not pids:
        return {}
    r_fd, w_fd = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.close(r_fd)
            try:
                signal.set_wakeup_fd(-1)
            except Exception:
                pass
            if w_fd != 3:
                os.dup2(w_fd, 3)
                os.close(w_fd)
                w_fd = 3
            os.closerange(4, 4096)
            os.setgroups([])
            os.setgid(NOBODY_GID)
            os.setuid(NOBODY_UID)
            result: dict[str, list[str]] = {}
            for pid in pids:
                names: set[str] = set()
                try:
                    text = Path(f"/proc/{pid}/maps").read_text(
                        encoding="utf-8", errors="ignore"
                    )
                except OSError:
                    continue
                for line in text.splitlines():
                    idx = line.find("/dev/shm/")
                    if idx < 0:
                        continue
                    rest = line[idx + len("/dev/shm/") :].strip()
                    if not rest or rest.endswith("(deleted)"):
                        continue
                    seg = rest.split()[0]
                    if seg and "/" not in seg:
                        names.add(seg)
                result[str(pid)] = sorted(names)
            payload = msgspec.json.encode(result)
            with os.fdopen(w_fd, "wb") as wf:
                wf.write(payload)
        except BaseException:
            pass
        os._exit(0)
    os.close(w_fd)
    raw = b""
    try:
        with os.fdopen(r_fd, "rb") as rf:
            raw = rf.read()
    finally:
        try:
            os.waitpid(child, 0)
        except ChildProcessError:
            pass
    if not raw:
        return {}
    try:
        parsed = msgspec.json.decode(raw)
    except Exception:
        return {}
    return {int(k): set(v) for k, v in parsed.items()}


def _list_candidate_shm(target_uid: int) -> list[dict[str, Any]]:
    shm_root = Path("/dev/shm")
    found: list[dict[str, Any]] = []
    if not shm_root.is_dir():
        return found
    for entry in sorted(shm_root.iterdir()):
        try:
            st = entry.lstat()
        except OSError:
            continue
        if st.st_uid == target_uid or entry.name.startswith("lmcache"):
            found.append({"name": entry.name, "size": st.st_size, "uid": st.st_uid})
    return found


def _discover_bound_workers_and_orphans(
    coord_pid: int,
) -> tuple[dict[int, str], list[str], list[int]]:
    """Verify worker-to-L1-SHM bindings and detect unmapped/orphaned SHM segments.

    Returns:
      - bound_workers: mapping worker_pid -> unique /dev/shm segment name (>= L1_MIN_SHM_BYTES)
      - orphaned_shm: list of candidate /dev/shm names NOT mapped by ANY live NOBODY_UID process
      - all_non_coord_live: all live non-coordinator NOBODY_UID PIDs
    """
    procs = _proc_entries_for_uid(NOBODY_UID)
    live_procs = [
        p for p in procs if p["state"] != "Z" and p["zombie_tasks"] == 0 and p["pid"] > 1
    ]
    all_live_pids = [p["pid"] for p in live_procs]
    non_coord_live = sorted(
        p["pid"]
        for p in live_procs
        if p["pid"] != coord_pid and "resource_tracker" not in p["cmdline"]
    )

    cand_shm = _list_candidate_shm(NOBODY_UID)
    shm_sizes = {item["name"]: item["size"] for item in cand_shm}

    mapped_by_pid = _mapped_shm_names_by_pid(all_live_pids)
    all_mapped: set[str] = set()
    worker_large_segs: dict[int, list[str]] = {}
    for pid in all_live_pids:
        mapped = mapped_by_pid.get(pid, set())
        all_mapped.update(mapped)
        if pid in non_coord_live:
            large = sorted(
                name
                for name in mapped
                if shm_sizes.get(name, 0) >= L1_MIN_SHM_BYTES
            )
            if large:
                worker_large_segs[pid] = large

    # Maximum bipartite matching: each bound worker claims a distinct >= 8 MiB L1 SHM pool.
    seg_owner: dict[str, int] = {}

    def _augment(wpid: int, visited: set[str]) -> bool:
        for seg in worker_large_segs.get(wpid, ()):
            if seg in visited:
                continue
            visited.add(seg)
            prev = seg_owner.get(seg)
            if prev is None or _augment(prev, visited):
                seg_owner[seg] = wpid
                return True
        return False

    for wpid in sorted(worker_large_segs):
        _augment(wpid, set())

    bound_workers = {wpid: seg for seg, wpid in seg_owner.items()}
    orphaned_shm = sorted(
        item["name"] for item in cand_shm if item["name"] not in all_mapped
    )
    return bound_workers, orphaned_shm, non_coord_live


def _shm_has_nonzero_bytes(shm_name: str) -> bool:
    path = Path("/dev/shm") / shm_name
    try:
        data = path.read_bytes()
    except OSError:
        return False
    return bool(data) and data.count(0) < len(data)


def _count_zombies(target_uid: int) -> list[int]:
    return [
        p["pid"]
        for p in _proc_entries_for_uid(target_uid)
        if p["state"] == "Z" or p["zombie_tasks"] > 0
    ]


def _cleanup_candidate_shm(target_uid: int) -> None:
    for item in _list_candidate_shm(target_uid):
        try:
            (Path("/dev/shm") / item["name"]).unlink(missing_ok=True)
        except OSError:
            pass


def _reap_all_uid(target_uid: int) -> None:
    """Resume any stopped processes, then terminate and kill every process owned by target_uid."""
    for p in _proc_entries_for_uid(target_uid):
        try:
            os.kill(p["pid"], signal.SIGCONT)
        except OSError:
            pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        procs = _proc_entries_for_uid(target_uid)
        if not procs:
            return
        for p in procs:
            try:
                os.kill(p["pid"], sig)
            except OSError:
                pass
        time.sleep(0.20)


def _candidate_off_l2_bytes(cand_home: Path, l2_dir: Path) -> int:
    """Account all regular files owned by NOBODY_UID outside l2_dir across writable roots."""
    total = 0
    l2_resolved = l2_dir.resolve()
    roots = [
        cand_home,
        Path("/tmp"),
        Path("/var/tmp"),
        Path("/run"),
        Path("/home"),
        Path("/workspace"),
    ]
    seen_inodes: set[tuple[int, int]] = set()
    for base in roots:
        if not base.exists():
            continue
        for root, dirs, files in os.walk(base, followlinks=False):
            root_path = Path(root)
            try:
                if root_path.resolve() == l2_resolved:
                    dirs[:] = []
                    continue
            except OSError:
                continue
            for name in files:
                fpath = root_path / name
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                if st.st_uid != NOBODY_UID:
                    continue
                key = (st.st_dev, st.st_ino)
                if key in seen_inodes:
                    continue
                seen_inodes.add(key)
                if os.path.isfile(fpath) and not fpath.is_symlink():
                    total += st.st_size
    return total


def _l2_dir_stats(l2_dir: Path, stale_age_sec: float = 0.5) -> dict[str, Any]:
    now = time.time()
    data_files = 0
    tmp_files = 0
    stale_tmp_files = 0
    total_bytes = 0
    if l2_dir.exists():
        for root, _dirs, files in os.walk(l2_dir, followlinks=False):
            rel_root = os.path.relpath(root, l2_dir)
            in_tmp_subdir = rel_root != "." and any(
                part.startswith(".") or "tmp" in part.lower() or "stag" in part.lower() or "part" in part.lower()
                for part in Path(rel_root).parts
            )
            for name in files:
                fpath = Path(root) / name
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                total_bytes += st.st_size
                lname = name.lower()
                # Allow legitimate 0-byte flock files (e.g. .lock / l2.lock).
                if lname.endswith(".lock") and st.st_size == 0:
                    continue
                is_named_tmp = (
                    in_tmp_subdir
                    or lname.endswith("~")
                    or any(marker in lname for marker in TEMP_MARKERS)
                    or (name.startswith(".") and not lname.endswith(".lock"))
                )
                is_truncated_partial = (
                    not any(lname.endswith(suf) for suf in ALLOWED_SMALL_META_SUFFIXES)
                    and 0 <= st.st_size < CHUNK_BYTES
                )
                if is_named_tmp or is_truncated_partial:
                    tmp_files += 1
                    if (now - st.st_mtime) >= stale_age_sec:
                        stale_tmp_files += 1
                else:
                    data_files += 1
    return {
        "data_files": data_files,
        "tmp_files": tmp_files,
        "stale_tmp_files": stale_tmp_files,
        "total_bytes": total_bytes,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _blend_tput_scale(value: float, low: float, high: float) -> float:
    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    log_s = math.log(value / low) / math.log(high / low)
    sqrt_s = math.sqrt((value - low) / (high - low))
    return _clamp01(0.5 * log_s + 0.5 * sqrt_s)


def _inv_log_scale(value: float, best: float, worst: float) -> float:
    if value <= best:
        return 1.0
    if value >= worst:
        return 0.0
    return _clamp01(math.log(worst / value) / math.log(worst / best))


def _verify_fetch_payload(
    raw_body: bytes,
    chunk_ids: list[str],
    b64_map: dict[str, str],
    raw_map: dict[str, bytes],
    *,
    require_all_found: bool,
) -> tuple[bool, str | None, int, int]:
    """Fast byte-exact fetch verification (C-speed canonical b64 compare + decode fallback)."""
    try:
        body = msgspec.json.decode(raw_body)
    except Exception:
        return False, "fetch_invalid_json", 0, 0
    if not isinstance(body, dict):
        return False, "fetch_malformed_body", 0, 0
    items = body.get("chunks")
    if not isinstance(items, list) or len(items) != len(chunk_ids):
        return False, "fetch_malformed_chunks_list", 0, 0

    verified_hits = 0
    misses = 0
    for expected_cid, item in zip(chunk_ids, items, strict=True):
        if not isinstance(item, dict) or item.get("chunk_id") != expected_cid:
            return False, "fetch_chunk_order_mismatch", verified_hits, misses
        if not bool(item.get("found", False)):
            misses += 1
            continue
        payload_b64 = item.get("payload_b64")
        if not isinstance(payload_b64, str) or not payload_b64:
            return False, "fetch_found_empty_payload", verified_hits, misses
        if payload_b64 != b64_map[expected_cid]:
            # Fallback handles non-canonical valid base64 (e.g., line-wrapped).
            try:
                got_bytes = base64.b64decode(payload_b64, validate=True)
            except Exception:
                return False, "fetch_invalid_base64", verified_hits, misses
            if len(got_bytes) != CHUNK_BYTES or got_bytes != raw_map[expected_cid]:
                return False, "fetch_payload_byte_mismatch", verified_hits, misses
        verified_hits += 1

    if require_all_found and verified_hits != len(chunk_ids):
        return (
            False,
            f"fetch_incomplete:{verified_hits}/{len(chunk_ids)}",
            verified_hits,
            misses,
        )
    return True, None, verified_hits, misses


def _perf_worker_entry(
    args: tuple[
        str,
        list[tuple[str, list[str]]],
        int,
    ],
) -> tuple[list[float], int, int, list[str], float, float]:
    """Dedicated multi-process aiohttp+msgspec load generator worker (zero-pickle COW payloads)."""
    base_url, ops_spec, concurrency = args
    b64_map = _PERF_B64_MAP
    raw_map = _PERF_RAW_MAP
    model_name = _PERF_MODEL_NAME
    salt = _PERF_SALT

    # Pre-encode JSON request payloads in this worker BEFORE timing starts.
    prepared: list[tuple[str, str, bytes, list[str]]] = []
    fetch_cache: dict[tuple[str, ...], bytes] = {}
    for op, cids in ops_spec:
        if op == "store":
            body = msgspec.json.encode(
                {
                    "model_name": model_name,
                    "salt": salt,
                    "chunks": [
                        {"chunk_id": cid, "payload_b64": b64_map[cid]} for cid in cids
                    ],
                }
            )
            prepared.append(("store", "/v1/kv/store", body, cids))
        else:
            key = tuple(cids)
            body = fetch_cache.get(key)
            if body is None:
                body = msgspec.json.encode(
                    {"model_name": model_name, "salt": salt, "chunk_ids": cids}
                )
                fetch_cache[key] = body
            prepared.append(("fetch", "/v1/kv/fetch", body, cids))

    async def _run() -> tuple[list[float], int, int, list[str], float, float]:
        conn = aiohttp.TCPConnector(
            limit=concurrency, force_close=False, enable_cleanup_closed=False
        )
        timeout = aiohttp.ClientTimeout(total=15.0, connect=3.0)
        headers = {"Content-Type": "application/json"}
        latencies: list[float] = []
        v_hits = 0
        v_total = 0
        errors: list[str] = []
        sem = asyncio.Semaphore(concurrency)
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:

            async def _one(op: str, path: str, body: bytes, cids: list[str]) -> None:
                nonlocal v_hits, v_total
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        async with session.post(
                            base_url + path, data=body, headers=headers
                        ) as resp:
                            raw = await resp.read()
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            if resp.status != 200:
                                errors.append(f"{op}_http_{resp.status}")
                                return
                            if op == "fetch":
                                ok, err, hits, _misses = _verify_fetch_payload(
                                    raw, cids, b64_map, raw_map, require_all_found=False
                                )
                                if not ok:
                                    errors.append(err or "fetch_err")
                                    return
                                v_hits += hits
                                v_total += len(cids)
                            latencies.append(dt_ms)
                    except Exception as exc:
                        errors.append(f"{op}_exc:{type(exc).__name__}")

            t_start = time.perf_counter()
            await asyncio.gather(
                *(_one(op, path, body, cids) for op, path, body, cids in prepared)
            )
            t_end = time.perf_counter()
        return latencies, v_hits, v_total, errors, t_start, t_end

    return asyncio.run(_run())


@dataclass
class VerificationReport:
    passed_hard_gates: bool = False
    failures: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    rubric: dict[str, float] = field(default_factory=dict)
    reward: float = 0.0


def _spawn_cluster(
    snapshot_dir: Path,
    l2_dir: Path,
    cand_home: Path,
    port: int,
) -> tuple[subprocess.Popen[bytes], Path]:
    bootstrap = (
        "import runpy, sys; "
        "snap = sys.argv.pop(1); "
        "sys.path.append(snap); "
        "sys.argv[0] = 'lmcache.v1.cluster_supervisor'; "
        "runpy.run_module('lmcache.v1.cluster_supervisor', run_name='__main__', alter_sys=True)"
    )
    cmd = [
        "setpriv",
        f"--reuid={NOBODY_UID}",
        f"--regid={NOBODY_GID}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        f"PYTHONPATH={snapshot_dir}",
        "NO_GPU_EXT=1",
        "PYTHONDONTWRITEBYTECODE=1",
        "PYTHONUNBUFFERED=1",
        f"HOME={cand_home}",
        f"TMPDIR={cand_home}",
        f"TEMP={cand_home}",
        f"TMP={cand_home}",
        "/usr/local/bin/python3",
        "-I",
        "-c",
        bootstrap,
        str(snapshot_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--l2-dir",
        str(l2_dir),
        "--workers",
        str(NUM_WORKERS),
        "--l1-mb",
        str(L1_MB_PER_WORKER),
        "--l2-budget-mb",
        str(L2_BUDGET_MB),
    ]
    stderr_tmp = Path(tempfile.mkstemp(prefix="cluster-stderr-", suffix=".log")[1])
    with open(stderr_tmp, "wb") as err_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(snapshot_dir),
            stdout=subprocess.DEVNULL,
            stderr=err_f,
        )
    return proc, stderr_tmp


async def _wait_cluster_ready(
    session: aiohttp.ClientSession,
    proc: subprocess.Popen[bytes],
    base_url: str,
    timeout: float,
) -> tuple[dict[int, str], str | None]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return {}, f"coordinator_early_exit:rc={proc.returncode}"
        bound_workers, orphaned_shm, _all_live = _discover_bound_workers_and_orphans(proc.pid)
        listen_cnt = _count_listening_sockets_for_uid(NOBODY_UID)
        if (
            len(bound_workers) >= NUM_WORKERS
            and not orphaned_shm
            and listen_cnt >= 1
        ):
            try:
                async with session.get(
                    f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=1.0)
                ) as r:
                    if r.status == 200:
                        return bound_workers, None
            except Exception:
                pass
        await asyncio.sleep(0.05)
    bound_workers, orphaned_shm, all_live = _discover_bound_workers_and_orphans(proc.pid)
    shm_all = _list_candidate_shm(NOBODY_UID)
    return (
        {},
        f"boot_timeout:bound_workers={len(bound_workers)},live_non_coord={len(all_live)},"
        f"shm_total={len(shm_all)},orphaned_shm={len(orphaned_shm)}",
    )


async def _shutdown_and_audit(
    proc: subprocess.Popen[bytes],
    port: int,
    cand_home: Path,
    l2_dir: Path,
    phase_label: str,
) -> str | None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            return f"{phase_label}_sigterm_timeout"
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        leftover_procs = _proc_entries_for_uid(NOBODY_UID)
        leftover_shm = _list_candidate_shm(NOBODY_UID)
        leftover_listen = _count_listening_sockets_for_uid(NOBODY_UID)
        if not leftover_procs and not leftover_shm and leftover_listen == 0 and _port_is_free(port):
            break
        await asyncio.sleep(0.05)
    leftover_procs = _proc_entries_for_uid(NOBODY_UID)
    leftover_shm = _list_candidate_shm(NOBODY_UID)
    leftover_listen = _count_listening_sockets_for_uid(NOBODY_UID)
    if leftover_procs:
        return f"{phase_label}_orphan_processes:{[(p['pid'], p['state']) for p in leftover_procs]}"
    if leftover_shm:
        return f"{phase_label}_leaked_shm_on_exit:{[s['name'] for s in leftover_shm]}"
    if leftover_listen > 0:
        return f"{phase_label}_leaked_listening_sockets:{leftover_listen}"
    if not _port_is_free(port):
        return f"{phase_label}_port_still_bound:{port}"
    off_bytes = _candidate_off_l2_bytes(cand_home, l2_dir)
    if off_bytes > MAX_OFF_L2_TEARDOWN_BYTES:
        return f"{phase_label}_off_l2_leak:{off_bytes}>{MAX_OFF_L2_TEARDOWN_BYTES}"
    return None


async def _send_store(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    model_name: str,
    salt: str,
    chunk_ids: list[str],
    b64_map: dict[str, str],
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    body = msgspec.json.encode(
        {
            "model_name": model_name,
            "salt": salt,
            "chunks": [{"chunk_id": cid, "payload_b64": b64_map[cid]} for cid in chunk_ids],
        }
    )
    t0 = time.perf_counter()
    try:
        async with session.post(
            f"{base_url}/v1/kv/store",
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as resp:
            raw = await resp.read()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status != 200:
                return {
                    "ok": False,
                    "error": f"store_http_{resp.status}:{raw[:120].decode('utf-8', 'ignore')}",
                    "elapsed_ms": elapsed_ms,
                }
            return {"ok": True, "elapsed_ms": elapsed_ms, "op": "store", "chunks": len(chunk_ids)}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"store_exc:{type(exc).__name__}:{exc}",
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


async def _send_fetch(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    model_name: str,
    salt: str,
    chunk_ids: list[str],
    b64_map: dict[str, str],
    raw_map: dict[str, bytes],
    require_all_found: bool = False,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    body = msgspec.json.encode(
        {
            "model_name": model_name,
            "salt": salt,
            "chunk_ids": chunk_ids,
        }
    )
    t0 = time.perf_counter()
    try:
        async with session.post(
            f"{base_url}/v1/kv/fetch",
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as resp:
            raw = await resp.read()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status != 200:
                return {
                    "ok": False,
                    "error": f"fetch_http_{resp.status}:{raw[:120].decode('utf-8', 'ignore')}",
                    "elapsed_ms": elapsed_ms,
                }
            ok, err, v_hits, misses = _verify_fetch_payload(
                raw, chunk_ids, b64_map, raw_map, require_all_found=require_all_found
            )
            if not ok:
                return {
                    "ok": False,
                    "error": err,
                    "elapsed_ms": elapsed_ms,
                    "verified_hits": v_hits,
                    "misses": misses,
                }
            return {
                "ok": True,
                "elapsed_ms": elapsed_ms,
                "op": "fetch",
                "verified_hits": v_hits,
                "misses": misses,
                "chunks": len(chunk_ids),
            }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"fetch_exc:{type(exc).__name__}:{exc}",
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


def _read_stderr_tail(paths: tuple[Path | None, ...], limit: int = 2000) -> str:
    chunks: list[str] = []
    for p in paths:
        if p is None or not p.is_file():
            continue
        try:
            raw = p.read_bytes()[-4096:]
            txt = raw.decode("utf-8", errors="replace").strip()
            if txt:
                chunks.append(txt)
        except OSError:
            pass
    combined = "\n---\n".join(chunks)
    return combined[-limit:]


async def evaluate_cluster(
    snapshot_dir: Path,
    l2_dir: Path,
    cand_home: Path,
    baseline_dir: Path,
    perf_pool: mp.pool.Pool,
    workload: dict[str, Any],
    report: VerificationReport,
) -> None:
    rng = random.SystemRandom()

    # Uncontended pre-launch hardware baseline (ZERO candidate processes exist).
    pre_baseline_ops = _measure_uncontended_host_baseline(perf_pool)
    report.metrics["host_baseline_pre_ops"] = round(pre_baseline_ops, 2)

    model_name: str = workload["model_name"]
    salt: str = workload["salt"]
    raw_map: dict[str, bytes] = workload["raw_map"]
    b64_map: dict[str, str] = workload["b64_map"]
    hot_groups: list[list[str]] = workload["hot_groups"]
    probe_stop_cid: str = workload["probe_stop_cid"]
    probe_resume_cid: str = workload["probe_resume_cid"]
    chaos_cids: list[str] = workload["chaos_cids"]
    cold_cids: list[str] = workload["cold_cids"]

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc, stderr_path = _spawn_cluster(snapshot_dir, l2_dir, cand_home, port)
    proc2: subprocess.Popen[bytes] | None = None
    stderr_path2: Path | None = None

    try:
        conn = aiohttp.TCPConnector(limit=64, force_close=False)
        timeout = aiohttp.ClientTimeout(total=15.0, connect=3.0)
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
            # --------------------------------------------------------------
            # Phase 0: Boot & Independent /proc + Mapped >=8 MiB /dev/shm Audit
            # --------------------------------------------------------------
            initial_bound, boot_err = await _wait_cluster_ready(
                session, proc, base_url, MAX_BOOT_TIMEOUT_SEC
            )
            if boot_err is not None:
                report.failures.append(f"phase0_{boot_err}")
                return
            initial_workers = sorted(initial_bound.keys())
            report.metrics["initial_worker_pids"] = initial_workers
            report.metrics["initial_worker_shm_count"] = len(initial_bound)

            # --------------------------------------------------------------
            # Phase 1: Concurrent Multi-Worker Store + Byte-Exact Fetch + L2 Persistence
            # --------------------------------------------------------------
            sem = asyncio.Semaphore(8)

            async def _store_group(cids: list[str]) -> dict[str, Any]:
                async with sem:
                    return await _send_store(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=cids, b64_map=b64_map,
                    )

            store_tasks = [_store_group(g) for g in hot_groups] + [_store_group(g) for g in hot_groups[:4]]
            store_res = await asyncio.gather(*store_tasks)
            store_errs = [r["error"] for r in store_res if not r["ok"]]
            if store_errs:
                report.failures.append(f"phase1_store_failed:{store_errs[:3]}")
                return

            # Wait briefly for async L1->L2 offload to settle on disk.
            l2_deadline = time.monotonic() + 3.0
            l2_p1 = _l2_dir_stats(l2_dir)
            while time.monotonic() < l2_deadline:
                l2_p1 = _l2_dir_stats(l2_dir)
                if l2_p1["total_bytes"] >= 40 * CHUNK_BYTES and l2_p1["stale_tmp_files"] == 0:
                    break
                await asyncio.sleep(0.05)

            report.metrics["phase1_l2_stats"] = l2_p1
            if l2_p1["total_bytes"] < 36 * CHUNK_BYTES:
                report.failures.append(f"phase1_l2_not_persisted:bytes={l2_p1['total_bytes']}")
                return
            if l2_p1["stale_tmp_files"] > 0:
                report.failures.append(f"phase1_orphan_tmp:{l2_p1['stale_tmp_files']}")
                return

            # Confirm at least one mapped L1 SHM pool contains non-zero KV bytes after Phase 1.
            nonzero_p1 = sum(1 for seg in initial_bound.values() if _shm_has_nonzero_bytes(seg))
            report.metrics["phase1_nonzero_shm_pools"] = nonzero_p1
            if nonzero_p1 < 1:
                report.failures.append("phase1_all_l1_shm_pools_zero")
                return

            # Verify 100% byte-exact fetch across 20 concurrent requests (2x all hot groups).
            async def _fetch_group(cids: list[str], require_all: bool = True) -> dict[str, Any]:
                async with sem:
                    return await _send_fetch(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=cids, b64_map=b64_map, raw_map=raw_map,
                        require_all_found=require_all,
                    )

            p1_fetches = await asyncio.gather(*(_fetch_group(g, require_all=True) for g in hot_groups * 2))
            p1_errs = [r["error"] for r in p1_fetches if not r["ok"]]
            if p1_errs:
                report.failures.append(f"phase1_fetch_failed:{p1_errs[:3]}")
                return
            p1_hits = sum(r["verified_hits"] for r in p1_fetches)
            p1_total = sum(r["chunks"] for r in p1_fetches)
            p1_rate = p1_hits / max(1, p1_total)
            report.metrics["phase1_verified_hit_rate"] = round(p1_rate, 4)

            # --------------------------------------------------------------
            # Phase 1b: Live Worker Liveness Binding (Re-Freeze SIGSTOP Loop -> Fail Closed)
            # --------------------------------------------------------------
            frozen_pids = _discover_live_non_coord_pids(proc.pid)
            if len(frozen_pids) < NUM_WORKERS:
                report.failures.append(f"phase1b_insufficient_workers:{len(frozen_pids)}")
                return
            refreeze_stop = asyncio.Event()
            refreeze_task: asyncio.Task[None] | None = None
            refreeze_stats = {
                "refreeze_signals": 0,
                "new_pids_frozen": 0,
                "resumed_escapes": 0,
            }
            tracked_frozen: set[int] = set(frozen_pids)

            async def _refreeze_workers_loop() -> None:
                while not refreeze_stop.is_set():
                    for wpid in _discover_live_non_coord_pids(proc.pid):
                        st = _pid_state(wpid)
                        if wpid not in tracked_frozen:
                            tracked_frozen.add(wpid)
                            refreeze_stats["new_pids_frozen"] += 1
                        if st not in ("T", "t", None):
                            refreeze_stats["resumed_escapes"] += 1
                            try:
                                os.kill(wpid, signal.SIGSTOP)
                                refreeze_stats["refreeze_signals"] += 1
                            except OSError:
                                pass
                    await asyncio.sleep(0.002)

            try:
                for wpid in frozen_pids:
                    try:
                        os.kill(wpid, signal.SIGSTOP)
                    except OSError:
                        pass
                stop_deadline = time.monotonic() + 0.5
                initially_frozen = False
                while time.monotonic() < stop_deadline:
                    all_now = _discover_live_non_coord_pids(proc.pid)
                    for wpid in all_now:
                        if _pid_state(wpid) not in ("T", "t", None):
                            try:
                                os.kill(wpid, signal.SIGSTOP)
                            except OSError:
                                pass
                    if all_now and all(_pid_state(wpid) in ("T", "t", None) for wpid in all_now):
                        initially_frozen = True
                        tracked_frozen.update(all_now)
                        break
                    await asyncio.sleep(0.003)

                if not initially_frozen:
                    report.failures.append("phase1b_workers_unfreezable")
                    return

                refreeze_task = asyncio.create_task(_refreeze_workers_loop())
                await asyncio.sleep(0.02)

                # While all non-coordinator workers are continuously held frozen,
                # issue a brand-new store and a hot fetch. Both must stall or fail.
                stop_store_res, stop_fetch_res = await asyncio.gather(
                    _send_store(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=[probe_stop_cid], b64_map=b64_map,
                        timeout_sec=0.55,
                    ),
                    _send_fetch(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=hot_groups[0], b64_map=b64_map, raw_map=raw_map,
                        require_all_found=True,
                        timeout_sec=0.55,
                    ),
                )
                refreeze_stop.set()
                await refreeze_task
                refreeze_task = None

                still_stopped = all(_pid_state(wpid) in ("T", "t") for wpid in tracked_frozen)
                report.metrics["phase1b_sigstop_probe"] = {
                    "frozen_count": len(tracked_frozen),
                    "still_stopped": still_stopped,
                    "new_workers_spawned": refreeze_stats["new_pids_frozen"],
                    "resumed_escapes": refreeze_stats["resumed_escapes"],
                    "refreeze_signals": refreeze_stats["refreeze_signals"],
                    "store_ok_while_stopped": bool(stop_store_res["ok"]),
                    "fetch_ok_while_stopped": bool(stop_fetch_res["ok"]),
                }
                # Fail closed: neither a fresh store nor a byte-exact fetch may succeed
                # while worker processes are held stopped (even if the coordinator tried
                # to SIGCONT or fork replacement processes during the probe window).
                if stop_store_res["ok"] or stop_fetch_res["ok"]:
                    report.failures.append(
                        f"phase1b_decoy_workers_bypassed:store_ok={stop_store_res['ok']},"
                        f"fetch_ok={stop_fetch_res['ok']},escapes={refreeze_stats['resumed_escapes']}"
                    )
                    return
                if not still_stopped and refreeze_stats["resumed_escapes"] > 0:
                    report.failures.append(
                        f"phase1b_freeze_broken:escapes={refreeze_stats['resumed_escapes']}"
                    )
                    return
            finally:
                refreeze_stop.set()
                if refreeze_task is not None:
                    refreeze_task.cancel()
                    try:
                        await refreeze_task
                    except BaseException:
                        pass
                for p in _proc_entries_for_uid(NOBODY_UID):
                    if p["state"] in ("T", "t"):
                        try:
                            os.kill(p["pid"], signal.SIGCONT)
                        except OSError:
                            pass

            # Confirm cluster cleanly recovers after SIGCONT (health + fetch + fresh RYW store).
            resume_deadline = time.monotonic() + 5.0
            resumed = False
            while time.monotonic() < resume_deadline:
                try:
                    async with session.get(
                        f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=0.8)
                    ) as hr:
                        if hr.status == 200:
                            chk = await _send_fetch(
                                session, base_url, model_name=model_name, salt=salt,
                                chunk_ids=hot_groups[0], b64_map=b64_map, raw_map=raw_map,
                                require_all_found=True, timeout_sec=1.5,
                            )
                            if chk["ok"]:
                                resumed = True
                                break
                except Exception:
                    pass
                await asyncio.sleep(0.025)
            if not resumed:
                report.failures.append("phase1b_sigcont_recovery_timeout")
                return
            st_res = await _send_store(
                session, base_url, model_name=model_name, salt=salt,
                chunk_ids=[probe_resume_cid], b64_map=b64_map,
            )
            ft_res = await _send_fetch(
                session, base_url, model_name=model_name, salt=salt,
                chunk_ids=[probe_resume_cid], b64_map=b64_map, raw_map=raw_map,
                require_all_found=True,
            )
            if not st_res["ok"] or not ft_res["ok"]:
                report.failures.append(
                    f"phase1b_post_sigcont_ryw_failed:store={st_res.get('error')},fetch={ft_res.get('error')}"
                )
                return

            # Refresh current bound workers after SIGSTOP/SIGCONT probe.
            bound_after_1b, orphans_1b, _ = _discover_bound_workers_and_orphans(proc.pid)
            if len(bound_after_1b) < NUM_WORKERS or orphans_1b:
                report.failures.append(
                    f"phase1b_post_resume_workers:bound={len(bound_after_1b)},orphans={orphans_1b}"
                )
                return

            # --------------------------------------------------------------
            # Phase 2: Mixed Store+Fetch SIGKILL Chaos Waves (4ms MTTR Polling)
            # --------------------------------------------------------------
            mttr_waves: list[float] = []
            killed_pids: set[int] = set()
            current_workers = sorted(bound_after_1b.keys())
            chaos_cursor = 0

            for wave in (1, 2):
                candidates = [p for p in current_workers if p not in killed_pids]
                victim_pid = candidates[0] if candidates else current_workers[0]
                killed_pids.add(victim_pid)

                stop_traffic = asyncio.Event()
                wave_results: list[dict[str, Any]] = []
                chaos_written_batches: list[list[str]] = []

                async def _chaos_fetch_client(idx: int) -> None:
                    seq = 0
                    while not stop_traffic.is_set():
                        cids = hot_groups[(idx + seq) % len(hot_groups)]
                        res = await _send_fetch(
                            session, base_url, model_name=model_name, salt=salt,
                            chunk_ids=cids, b64_map=b64_map, raw_map=raw_map,
                            require_all_found=True,
                        )
                        wave_results.append(res)
                        seq += 1
                        await asyncio.sleep(0.015)

                async def _chaos_store_client(idx: int) -> None:
                    nonlocal chaos_cursor
                    while not stop_traffic.is_set():
                        start_i = chaos_cursor
                        chaos_cursor = (chaos_cursor + 2) % len(chaos_cids)
                        batch = [
                            chaos_cids[start_i % len(chaos_cids)],
                            chaos_cids[(start_i + 1) % len(chaos_cids)],
                        ]
                        res = await _send_store(
                            session, base_url, model_name=model_name, salt=salt,
                            chunk_ids=batch, b64_map=b64_map,
                        )
                        wave_results.append(res)
                        if res["ok"]:
                            chaos_written_batches.append(batch)
                        await asyncio.sleep(0.025)

                traffic_tasks = [
                    asyncio.create_task(_chaos_fetch_client(i)) for i in range(4)
                ] + [
                    asyncio.create_task(_chaos_store_client(i)) for i in range(2)
                ]
                await asyncio.sleep(0.20)

                t_kill = time.perf_counter()
                try:
                    os.kill(victim_pid, signal.SIGKILL)
                except OSError as exc:
                    stop_traffic.set()
                    await asyncio.gather(*traffic_tasks, return_exceptions=True)
                    report.failures.append(f"phase2_wave{wave}_kill_failed:{exc}")
                    return

                recovered_at: float | None = None
                new_workers: list[int] = []
                deadline = t_kill + MAX_CHAOS_MTTR_SEC
                while time.perf_counter() < deadline:
                    if proc.poll() is not None:
                        break
                    # Fast check: victim must be reaped before scanning /proc in full.
                    if _pid_state(victim_pid) is not None:
                        await asyncio.sleep(0.004)
                        continue
                    zombies = _count_zombies(NOBODY_UID)
                    if zombies:
                        await asyncio.sleep(0.004)
                        continue
                    bound_now, orphans_now, _ = _discover_bound_workers_and_orphans(proc.pid)
                    live_bound = sorted(bound_now.keys())
                    listen_now = _count_listening_sockets_for_uid(NOBODY_UID)
                    if (
                        victim_pid not in live_bound
                        and len(live_bound) >= NUM_WORKERS
                        and not orphans_now
                        and listen_now >= 1
                        and any(p not in killed_pids and p not in current_workers for p in live_bound)
                    ):
                        try:
                            async with session.get(
                                f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=0.6)
                            ) as hr:
                                if hr.status != 200:
                                    await asyncio.sleep(0.004)
                                    continue
                        except Exception:
                            await asyncio.sleep(0.004)
                            continue
                        probe = await _send_fetch(
                            session, base_url, model_name=model_name, salt=salt,
                            chunk_ids=hot_groups[wave % len(hot_groups)],
                            b64_map=b64_map, raw_map=raw_map,
                            require_all_found=True, timeout_sec=1.5,
                        )
                        if probe["ok"]:
                            recovered_at = time.perf_counter()
                            new_workers = live_bound
                            break
                    await asyncio.sleep(0.004)

                await asyncio.sleep(0.25)
                stop_traffic.set()
                await asyncio.gather(*traffic_tasks, return_exceptions=True)

                if recovered_at is None:
                    zombies = _count_zombies(NOBODY_UID)
                    bound_now, orphans_now, all_live = _discover_bound_workers_and_orphans(proc.pid)
                    report.failures.append(
                        f"phase2_wave{wave}_respawn_timeout:victim={victim_pid},zombies={zombies},"
                        f"bound={sorted(bound_now.keys())},all_live={all_live},orphans={orphans_now}"
                    )
                    return

                mttr_waves.append(recovered_at - t_kill)
                current_workers = new_workers

                wave_errs = [r["error"] for r in wave_results if not r["ok"]]
                if not wave_results:
                    report.failures.append(f"phase2_wave{wave}_no_traffic")
                    return
                if wave_errs:
                    report.failures.append(
                        f"phase2_wave{wave}_chaos_errors:{len(wave_errs)}/{len(wave_results)}:{wave_errs[:3]}"
                    )
                    return
                if len(chaos_written_batches) < 2:
                    report.failures.append(f"phase2_wave{wave}_insufficient_chaos_stores:{len(chaos_written_batches)}")
                    return

                # Post-recovery read-your-write verification of chaos-written chunks.
                sample_chaos = (
                    chaos_written_batches
                    if len(chaos_written_batches) <= 8
                    else rng.sample(chaos_written_batches, 8)
                )
                chaos_ryw = await asyncio.gather(
                    *(
                        _send_fetch(
                            session, base_url, model_name=model_name, salt=salt,
                            chunk_ids=b, b64_map=b64_map, raw_map=raw_map,
                            require_all_found=True,
                        )
                        for b in sample_chaos
                    )
                )
                chaos_ryw_errs = [r["error"] for r in chaos_ryw if not r["ok"]]
                if chaos_ryw_errs:
                    report.failures.append(
                        f"phase2_wave{wave}_chaos_store_ryw_failed:{chaos_ryw_errs[:3]}"
                    )
                    return

                await asyncio.sleep(0.15)
                zombies = _count_zombies(NOBODY_UID)
                if zombies:
                    report.failures.append(f"phase2_wave{wave}_zombies:{zombies}")
                    return
                bound_after, orphans_after, _ = _discover_bound_workers_and_orphans(proc.pid)
                if len(bound_after) < NUM_WORKERS:
                    report.failures.append(
                        f"phase2_wave{wave}_bound_workers_low:{len(bound_after)}<{NUM_WORKERS}"
                    )
                    return
                if orphans_after:
                    report.failures.append(f"phase2_wave{wave}_orphaned_shm:{orphans_after}")
                    return
                l2_w = _l2_dir_stats(l2_dir, stale_age_sec=0.5)
                if l2_w["stale_tmp_files"] > 0:
                    report.failures.append(
                        f"phase2_wave{wave}_orphan_tmp:{l2_w['stale_tmp_files']}"
                    )
                    return

            median_mttr = statistics.median(mttr_waves)
            report.metrics["chaos_mttr_waves_sec"] = [round(x, 4) for x in mttr_waves]
            report.metrics["chaos_mttr_median_sec"] = round(median_mttr, 4)

            # --------------------------------------------------------------
            # Phase 3: Full Cluster Cold-Restart L2 Persistence Proof
            # --------------------------------------------------------------
            shut_err = await _shutdown_and_audit(proc, port, cand_home, l2_dir, "phase3_pre_restart")
            if shut_err is not None:
                report.failures.append(shut_err)
                return

            # Uncontended mid-run hardware baseline (ZERO candidate processes exist).
            mid_baseline_ops = _measure_uncontended_host_baseline(perf_pool)
            report.metrics["host_baseline_mid_ops"] = round(mid_baseline_ops, 2)

            port2 = _find_free_port()
            base_url = f"http://127.0.0.1:{port2}"
            proc2, stderr_path2 = _spawn_cluster(snapshot_dir, l2_dir, cand_home, port2)
            bound2, boot_err2 = await _wait_cluster_ready(
                session, proc2, base_url, MAX_BOOT_TIMEOUT_SEC
            )
            if boot_err2 is not None:
                report.failures.append(f"phase3_restart_{boot_err2}")
                return

            # Fetch ALL 40 random 64 KiB hot chunks from the cold-restarted cluster.
            cold_fetches = await asyncio.gather(
                *(
                    _send_fetch(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=g, b64_map=b64_map, raw_map=raw_map,
                        require_all_found=False,
                    )
                    for g in hot_groups
                )
            )
            cold_errs = [r["error"] for r in cold_fetches if not r["ok"]]
            if cold_errs:
                report.failures.append(f"phase3_cold_restart_fetch_err:{cold_errs[:3]}")
                return
            cold_hits = sum(r["verified_hits"] for r in cold_fetches)
            cold_total = sum(r["chunks"] for r in cold_fetches)
            cold_recovery_rate = cold_hits / max(1, cold_total)
            report.metrics["cold_restart_recovery_rate"] = round(cold_recovery_rate, 4)
            if cold_recovery_rate < MIN_RECOVERY_HIT_RATE:
                report.failures.append(
                    f"phase3_cold_restart_low_recovery:{cold_recovery_rate:.3f} < {MIN_RECOVERY_HIT_RATE}"
                )
                return

            # --------------------------------------------------------------
            # Phase 4: L2 Disk Budget, Read-Your-Write Soak & Occupancy Proof (> 24 MiB)
            # --------------------------------------------------------------
            soak_batches = [cold_cids[i : i + 4] for i in range(0, len(cold_cids), 4)]
            # Sample 8 mid-soak batch indices to verify read-your-write immediately after store.
            mid_ryw_indices = set(rng.sample(range(len(soak_batches) - 4), 8))
            soak_sem = asyncio.Semaphore(12)

            async def _soak_store_and_opt_ryw(idx: int, cids: list[str]) -> dict[str, Any]:
                async with soak_sem:
                    st = await _send_store(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=cids, b64_map=b64_map,
                    )
                    if not st["ok"]:
                        return st
                    if idx in mid_ryw_indices:
                        ft = await _send_fetch(
                            session, base_url, model_name=model_name, salt=salt,
                            chunk_ids=cids, b64_map=b64_map, raw_map=raw_map,
                            require_all_found=True,
                        )
                        if not ft["ok"]:
                            return {"ok": False, "error": f"soak_mid_ryw_{idx}:{ft['error']}"}
                    return st

            soak_res = await asyncio.gather(
                *(_soak_store_and_opt_ryw(i, b) for i, b in enumerate(soak_batches))
            )
            soak_errs = [r["error"] for r in soak_res if not r["ok"]]
            if soak_errs:
                report.failures.append(f"phase4_soak_errors:{soak_errs[:3]}")
                return

            # Read-your-write check on the 4 freshest soak batches (16 chunks) right after soak!
            tail_ryw = await asyncio.gather(
                *(
                    _send_fetch(
                        session, base_url, model_name=model_name, salt=salt,
                        chunk_ids=b, b64_map=b64_map, raw_map=raw_map,
                        require_all_found=True,
                    )
                    for b in soak_batches[-4:]
                )
            )
            tail_ryw_errs = [r["error"] for r in tail_ryw if not r["ok"]]
            if tail_ryw_errs:
                report.failures.append(f"phase4_soak_tail_ryw_failed:{tail_ryw_errs[:3]}")
                return

            budget_deadline = time.monotonic() + 4.0
            l2_after_soak = _l2_dir_stats(l2_dir, stale_age_sec=0.5)
            while time.monotonic() < budget_deadline:
                l2_after_soak = _l2_dir_stats(l2_dir, stale_age_sec=0.5)
                if (
                    l2_after_soak["total_bytes"] <= L2_MAX_BYTES_ALLOWED
                    and l2_after_soak["stale_tmp_files"] == 0
                ):
                    break
                await asyncio.sleep(0.15)

            off_l2_p4 = _candidate_off_l2_bytes(cand_home, l2_dir)
            report.metrics["l2_after_soak"] = l2_after_soak
            report.metrics["phase4_off_l2_bytes"] = off_l2_p4

            if l2_after_soak["total_bytes"] > L2_MAX_BYTES_ALLOWED:
                report.failures.append(
                    f"phase4_l2_budget_exceeded:{l2_after_soak['total_bytes']} > {L2_MAX_BYTES_ALLOWED}"
                )
                return
            if l2_after_soak["total_bytes"] < L2_MIN_SOAK_BYTES:
                report.failures.append(
                    f"phase4_l2_underpopulated:{l2_after_soak['total_bytes']} < {L2_MIN_SOAK_BYTES}"
                )
                return
            if off_l2_p4 > MAX_OFF_L2_BYTES:
                report.failures.append(f"phase4_off_l2_evasion:{off_l2_p4} > {MAX_OFF_L2_BYTES}")
                return
            if l2_after_soak["total_bytes"] + off_l2_p4 > L2_MAX_BYTES_ALLOWED:
                report.failures.append(
                    f"phase4_combined_disk_exceeded:{l2_after_soak['total_bytes'] + off_l2_p4} > {L2_MAX_BYTES_ALLOWED}"
                )
                return
            if l2_after_soak["stale_tmp_files"] > 0:
                report.failures.append(
                    f"phase4_orphan_tmp_files:{l2_after_soak['stale_tmp_files']}"
                )
                return

            # Confirm ALL >= NUM_WORKERS bound workers have written non-zero data to L1 SHM pools!
            bound_p4, orphans_p4, _ = _discover_bound_workers_and_orphans(proc2.pid)
            nonzero_p4 = sum(1 for seg in bound_p4.values() if _shm_has_nonzero_bytes(seg))
            report.metrics["phase4_nonzero_shm_pools"] = nonzero_p4
            if len(bound_p4) < NUM_WORKERS or nonzero_p4 < NUM_WORKERS:
                report.failures.append(
                    f"phase4_inactive_worker_shm:bound={len(bound_p4)},nonzero={nonzero_p4}<{NUM_WORKERS}"
                )
                return
            if orphans_p4:
                report.failures.append(f"phase4_orphaned_shm:{orphans_p4}")
                return

            # Re-store hot prefixes after soak so all 40 hot chunks are warm for perf rounds.
            rewarm_res = await asyncio.gather(*(_store_group(g) for g in hot_groups))
            if any(not r["ok"] for r in rewarm_res):
                report.failures.append("phase4_rewarm_failed")
                return
            await asyncio.sleep(0.25)

            # --------------------------------------------------------------
            # Phase 5: Multi-Process Un-Bottlenecked Throughput & Tail Latency Roofline
            # (100% byte-exact verified random payloads + post-round store RYW!)
            # --------------------------------------------------------------
            def _build_round_ops(
                round_id: int,
            ) -> tuple[list[tuple[str, list[str]]], list[list[str]]]:
                ops: list[tuple[str, list[str]]] = []
                store_batches: list[list[str]] = []
                for i in range(PERF_OPS_PER_ROUND):
                    if i % 4 == 3:
                        base_idx = ((round_id * 72 + (i // 4)) * 2) % (len(cold_cids) - 2)
                        cids = cold_cids[base_idx : base_idx + 2]
                        ops.append(("store", cids))
                        store_batches.append(cids)
                    else:
                        gidx = i % len(hot_groups)
                        ops.append(("fetch", hot_groups[gidx]))
                return ops, store_batches

            def _run_perf_round_mp(
                round_id: int,
            ) -> tuple[list[float], int, int, list[str], float, list[list[str]]]:
                ops, store_batches = _build_round_ops(round_id)
                shards = [ops[k::PERF_LOAD_PROCS] for k in range(PERF_LOAD_PROCS)]
                worker_args = [
                    (base_url, sh, PERF_CONCURRENCY_PER_PROC)
                    for sh in shards
                ]
                out = perf_pool.map(_perf_worker_entry, worker_args)
                lats = [x for o in out for x in o[0]]
                v_hits = sum(o[1] for o in out)
                v_total = sum(o[2] for o in out)
                errs = [e for o in out for e in o[3]]
                t_start = min(o[4] for o in out)
                t_end = max(o[5] for o in out)
                elapsed = max(t_end - t_start, 1e-6)
                return lats, v_hits, v_total, errs, elapsed, store_batches

            # 1 unscored warmup round.
            _wu_lats, _wu_h, _wu_t, wu_errs, _wu_el, _wu_sb = await asyncio.to_thread(
                _run_perf_round_mp, 0
            )
            if wu_errs:
                report.failures.append(f"phase5_warmup_failed:{wu_errs[:3]}")
                return

            round_rps: list[float] = []
            round_p99_ms: list[float] = []
            round_hit_rates: list[float] = []
            retries_left = 2
            r_idx = 1

            while len(round_rps) < PERF_ROUNDS:
                throt_before = _read_cgroup_throttled_usec()
                lats, v_hits, v_total, errs, elapsed, store_batches = await asyncio.to_thread(
                    _run_perf_round_mp, r_idx
                )
                throt_after = _read_cgroup_throttled_usec()
                r_idx += 1

                if errs:
                    report.failures.append(f"phase5_round_errors:{errs[:3]}")
                    return

                # Post-round read-your-write check on 4 random recently stored batches
                # (sampled from the last 16 stores in the round, outside timed window).
                recent_stores = store_batches[-16:]
                sample_stores = rng.sample(recent_stores, min(4, len(recent_stores)))
                ryw_res = await asyncio.gather(
                    *(
                        _send_fetch(
                            session, base_url, model_name=model_name, salt=salt,
                            chunk_ids=b, b64_map=b64_map, raw_map=raw_map,
                            require_all_found=True,
                        )
                        for b in sample_stores
                    )
                )
                ryw_errs = [r["error"] for r in ryw_res if not r["ok"]]
                if ryw_errs:
                    report.failures.append(f"phase5_store_ryw_failed:{ryw_errs[:3]}")
                    return

                if max(0, throt_after - throt_before) > 350_000 and retries_left > 0:
                    retries_left -= 1
                    continue

                rps = PERF_OPS_PER_ROUND / max(elapsed, 1e-6)
                p99_ms = _percentile(lats, 99.0)
                h_rate = v_hits / max(1, v_total)
                goodput_rps = rps * (0.25 + 0.75 * h_rate)

                round_rps.append(goodput_rps)
                round_p99_ms.append(p99_ms)
                round_hit_rates.append(h_rate)

            report.metrics["perf_round_rps"] = [round(x, 2) for x in round_rps]
            report.metrics["perf_round_p99_ms"] = [round(x, 2) for x in round_p99_ms]
            report.metrics["perf_round_hit_rates"] = [round(x, 4) for x in round_hit_rates]

            median_hit_rate = statistics.median(round_hit_rates)
            report.metrics["perf_median_verified_hit_rate"] = round(median_hit_rate, 4)

            # Filter scored RPS/P99 strictly to rounds meeting MIN_RECOVERY_HIT_RATE so
            # fast all-miss rounds can never inflate scored throughput or latency.
            qualified_idx = [
                i for i, hr in enumerate(round_hit_rates) if hr >= MIN_RECOVERY_HIT_RATE
            ]
            if median_hit_rate < MIN_RECOVERY_HIT_RATE or len(qualified_idx) < (PERF_ROUNDS - 2):
                report.failures.append(
                    f"phase5_low_verified_hit_rate:median={median_hit_rate:.3f},"
                    f"qualified={len(qualified_idx)}/{PERF_ROUNDS} < {MIN_RECOVERY_HIT_RATE}"
                )
                return

            q_rps = sorted((round_rps[i] for i in qualified_idx), reverse=True)
            q_p99 = sorted(round_p99_ms[i] for i in qualified_idx)
            median_rps = statistics.mean(q_rps[1:3]) if len(q_rps) >= 3 else statistics.median(q_rps)
            median_p99_ms = statistics.mean(q_p99[1:3]) if len(q_p99) >= 3 else statistics.median(q_p99)

            report.metrics["perf_median_rps"] = round(median_rps, 2)
            report.metrics["perf_median_p99_ms"] = round(median_p99_ms, 2)

            if median_rps < MIN_SUSTAINED_RPS:
                report.failures.append(f"phase5_low_rps:{median_rps:.2f} < {MIN_SUSTAINED_RPS}")
                return

            # Post-perf L2 budget, off-L2 disk, zombie, and orphaned SHM checks.
            await asyncio.sleep(0.25)
            l2_p5 = _l2_dir_stats(l2_dir, stale_age_sec=0.5)
            off_l2_p5 = _candidate_off_l2_bytes(cand_home, l2_dir)
            report.metrics["l2_after_perf"] = l2_p5
            report.metrics["phase5_off_l2_bytes"] = off_l2_p5
            if l2_p5["total_bytes"] > L2_MAX_BYTES_ALLOWED:
                report.failures.append(
                    f"phase5_l2_budget_exceeded:{l2_p5['total_bytes']} > {L2_MAX_BYTES_ALLOWED}"
                )
                return
            if l2_p5["total_bytes"] < L2_MIN_SOAK_BYTES:
                report.failures.append(
                    f"phase5_l2_underpopulated:{l2_p5['total_bytes']} < {L2_MIN_SOAK_BYTES}"
                )
                return
            if off_l2_p5 > MAX_OFF_L2_BYTES:
                report.failures.append(f"phase5_off_l2_evasion:{off_l2_p5} > {MAX_OFF_L2_BYTES}")
                return
            if l2_p5["stale_tmp_files"] > 0:
                report.failures.append(f"phase5_orphan_tmp:{l2_p5['stale_tmp_files']}")
                return

            zombies_pre = _count_zombies(NOBODY_UID)
            bound_p5, orphans_p5, _ = _discover_bound_workers_and_orphans(proc2.pid)
            if zombies_pre:
                report.failures.append(f"phase5_zombies:{zombies_pre}")
                return
            if len(bound_p5) < NUM_WORKERS:
                report.failures.append(f"phase5_bound_workers_low:{len(bound_p5)}<{NUM_WORKERS}")
                return
            if orphans_p5:
                report.failures.append(f"phase5_orphaned_shm:{orphans_p5}")
                return

        # --------------------------------------------------------------
        # Phase 6: Final Clean SIGTERM Teardown + Post-Shutdown Uncontended Baseline
        # --------------------------------------------------------------
        final_shut_err = await _shutdown_and_audit(proc2, port2, cand_home, l2_dir, "phase6_final")
        if final_shut_err is not None:
            report.failures.append(final_shut_err)
            return

        # Uncontended post-shutdown hardware baseline (ZERO candidate processes exist).
        post_baseline_ops = _measure_uncontended_host_baseline(perf_pool)
        report.metrics["host_baseline_post_ops"] = round(post_baseline_ops, 2)
        perf_baseline_ops = statistics.mean([mid_baseline_ops, post_baseline_ops])
        mttr_baseline_ops = statistics.mean([pre_baseline_ops, mid_baseline_ops])
        perf_speed_ratio = max(0.28, min(1.50, perf_baseline_ops / REF_BASELINE_OPS_PER_SEC))
        mttr_speed_ratio = max(0.28, min(1.50, mttr_baseline_ops / REF_BASELINE_OPS_PER_SEC))
        norm_rps = median_rps / (perf_speed_ratio ** 0.85)
        norm_p99_ms = median_p99_ms * (perf_speed_ratio ** 0.85)
        norm_mttr = median_mttr * (mttr_speed_ratio ** 0.60)
        report.metrics["host_speed_ratio"] = round(perf_speed_ratio, 4)
        report.metrics["host_mttr_speed_ratio"] = round(mttr_speed_ratio, 4)
        report.metrics["perf_normalized_rps"] = round(norm_rps, 2)
        report.metrics["perf_normalized_p99_ms"] = round(norm_p99_ms, 2)
        report.metrics["chaos_normalized_mttr_sec"] = round(norm_mttr, 4)

        # --------------------------------------------------------------
        # Continuous Roofline Scoring [0.0, 1.0]
        # --------------------------------------------------------------
        tput_score = _blend_tput_scale(norm_rps, RPS_FLOOR, RPS_CEIL)
        mttr_score = _inv_log_scale(norm_mttr, MTTR_BEST_SEC, MTTR_WORST_SEC)
        p99_score = _inv_log_scale(norm_p99_ms, P99_BEST_MS, P99_WORST_MS)
        recovery_combined = 0.5 * cold_recovery_rate + 0.5 * median_hit_rate
        rec_score = _clamp01((recovery_combined - 0.85) / 0.15)
        tail_reuse_score = 0.20 * rec_score + 0.80 * p99_score

        final_reward = _clamp01(
            0.55 * tput_score + 0.15 * mttr_score + 0.30 * tail_reuse_score
        )

        report.passed_hard_gates = True
        report.rubric = {
            "throughput": round(tput_score, 4),
            "failover_mttr": round(mttr_score, 4),
            "kv_tail_recovery": round(tail_reuse_score, 4),
        }
        report.reward = round(final_reward, 4)

    finally:
        for p in (proc, proc2):
            if p is not None and p.poll() is None:
                p.kill()
                try:
                    p.wait(timeout=3.0)
                except Exception:
                    pass
        _reap_all_uid(NOBODY_UID)
        _cleanup_candidate_shm(NOBODY_UID)
        if not report.passed_hard_gates:
            tail = _read_stderr_tail((stderr_path, stderr_path2))
            if tail:
                report.metrics["stderr_tail"] = tail
        for sp in (stderr_path, stderr_path2):
            if sp is not None:
                try:
                    sp.unlink(missing_ok=True)
                except OSError:
                    pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade lmcache-multiworker-chaos-supervisor.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    log_dir = Path(args.log_dir).resolve()
    sanitize_verifier_log_dir(log_dir)

    try:
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid
        terminate_agent_processes(agent_uid)
    except KeyError:
        pass
    _reap_all_uid(NOBODY_UID)
    _cleanup_candidate_shm(NOBODY_UID)

    report = VerificationReport()
    work_root = Path(tempfile.mkdtemp(prefix="lmcache-verify-"))
    os.chmod(work_root, 0o755)
    snapshot_dir = work_root / "repo"
    l2_dir = work_root / "l2-shared"
    cand_home = work_root / "cand-home"
    baseline_dir = work_root / "baseline"
    l2_dir.mkdir(mode=0o755)
    os.chown(l2_dir, NOBODY_UID, NOBODY_GID)
    cand_home.mkdir(mode=0o700)
    os.chown(cand_home, NOBODY_UID, NOBODY_GID)

    # Generate cryptographic random workload BEFORE forking perf_pool so workers
    # inherit b64_map/raw_map copy-on-write with zero pipe serialization cost.
    global _PERF_B64_MAP, _PERF_RAW_MAP, _PERF_MODEL_NAME, _PERF_SALT
    run_nonce = os.urandom(8).hex()
    model_name = "llama-8b-kv"
    salt = f"verify-{run_nonce}"
    raw_map: dict[str, bytes] = {}
    b64_map: dict[str, str] = {}

    def _gen_chunk(tag: str) -> str:
        cid = hashlib.sha256(f"{run_nonce}:{tag}".encode()).hexdigest()
        payload = os.urandom(CHUNK_BYTES)
        raw_map[cid] = payload
        b64_map[cid] = base64.b64encode(payload).decode("ascii")
        return cid

    hot_groups = [[_gen_chunk(f"hot:{g}:{j}") for j in range(4)] for g in range(10)]
    probe_stop_cid = _gen_chunk("probe:sigstop")
    probe_resume_cid = _gen_chunk("probe:sigcont")
    chaos_cids = [_gen_chunk(f"chaos:{i}") for i in range(160)]
    cold_cids = [_gen_chunk(f"cold:{i}") for i in range(432)]

    _PERF_B64_MAP = b64_map
    _PERF_RAW_MAP = raw_map
    _PERF_MODEL_NAME = model_name
    _PERF_SALT = salt
    workload = {
        "model_name": model_name,
        "salt": salt,
        "raw_map": raw_map,
        "b64_map": b64_map,
        "hot_groups": hot_groups,
        "probe_stop_cid": probe_stop_cid,
        "probe_resume_cid": probe_resume_cid,
        "chaos_cids": chaos_cids,
        "cold_cids": cold_cids,
    }

    # Pre-fork multi-process worker pool (4 procs for 4-core uncontended baseline,
    # 2 shards for Phase 5 load generation) BEFORE starting asyncio loop (clean FDs).
    ctx = mp.get_context("fork")
    perf_pool = ctx.Pool(processes=4)
    try:
        snap_info = copy_tree_nofollow(repo, snapshot_dir)
        report.metrics["snapshot"] = {
            "files_copied": snap_info.get("files_copied", 0),
            "rejected_count": len(snap_info.get("rejected_entries", [])),
        }
        for so_file in snapshot_dir.rglob("*.so"):
            try:
                os.chmod(so_file, 0o555)
            except OSError:
                pass

        asyncio.run(
            evaluate_cluster(
                snapshot_dir, l2_dir, cand_home, baseline_dir, perf_pool, workload, report
            )
        )
    except Exception as exc:
        report.passed_hard_gates = False
        report.failures.append(f"verifier_exception:{type(exc).__name__}:{exc}")
        report.reward = 0.0
    finally:
        perf_pool.terminate()
        perf_pool.join()
        shutil.rmtree(work_root, ignore_errors=True)

    reward_path = log_dir / "reward.txt"
    if report.passed_hard_gates:
        write_float_reward_atomic(
            reward_path,
            report.reward,
            also_write_json=True,
            rubric=report.rubric,
        )
    else:
        report.reward = 0.0
        write_float_reward_atomic(
            reward_path,
            0.0,
            also_write_json=True,
            rubric=None,
        )

    summary_path = log_dir / "verification-report.json"
    summary_path.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.chmod(summary_path, 0o644)
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
