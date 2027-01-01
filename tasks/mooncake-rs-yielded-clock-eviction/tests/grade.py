#!/usr/bin/env python3
"""Root-side trusted parent verifier for Mooncake Store-RS yielded CLOCK eviction.

Security & anti-gaming architecture:
- Runs strictly as root; candidate Rust code is NEVER compiled or executed as root.
- Verifies all Cargo.toml, Cargo.lock, and build.rs files under /workspace/mooncake
  against the immutable root-only SHA-256 baseline manifest using O_NOFOLLOW opens.
- Snapshots ONLY crates/mooncake-store-client/src using copy_tree_nofollow(..., strict=True)
  into a root-owned staging area and overlays it onto a pristine baseline workspace.
- Wraps candidate `src/lib.rs` and `src/client/mod.rs` using root-owned `include!()`
  wrappers (immune to trailing `#[path]` / `#[cfg(any())]` attributes or shadowing)
  exposing only a minimal zero-logic forwarding bridge (`__verifier_clock_bridge`).
- Compiles the trusted verifier driver as a SEPARATE external Cargo crate
  (`verifier-clock-runner`) depending on `mooncake-store-client` via path dependency,
  strictly under unprivileged uid=65533 (baseline) / uid=65534 (candidate), offline
  with `setpriv --no-new-privs`, `env -i`, read-only `/opt/cargo-vendor`, and clean
  per-run `CARGO_TARGET_DIR` inside `/tmp`.
- Enforces strictly non-overlapping alternating phases (B0 -> C0 -> B1 -> C1 -> ...):
  baseline and candidate workers are NEVER alive simultaneously. Before every baseline
  round, every candidate round, and every CPU drift probe, all UID 65533/65534
  processes are terminated via `verifier_lib.terminate_agent_processes` and asserted
  absent from `/proc`. Both workers are pinned to the same CPU affinity mask via
  `taskset` and candidate process/thread counts are bounded via `/proc` inspection.
- Delivers session_nonce exclusively inside the first O_CLOEXEC pipe frame (never argv/env).
- Receives ONLY raw per-check observations from the external runner (never an in-process
  `all_ok` boolean) and grades 100% of correctness, victim-protection, concurrency,
  and 2M-scale read-credit invariants in the trusted root parent.
- Owns 100% of scored timing strictly in the trusted root parent (`time.perf_counter()`),
  issuing parent-seeded batched hit-report bursts (`BURST_LEN` calls per timed RPC) so
  candidate latency measures real eviction/hit-report work rather than pipe RTT, with
  pre/mid/post CPU calibration probes (`<= 10%` drift fail-closed).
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
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward
import verifier_lib
import verifier_pipe

BASELINE_UID = 65533
BASELINE_GID = 65533
CANDIDATE_UID = 65534
CANDIDATE_GID = 65534

CARGO_VENDOR_CFG = Path("/opt/cargo-vendor.config.toml")
CARGO_BUILD_JOBS = "4"

# Benchmark & roofline parameters (calibrated for 0G 8-CPU Docker execution).
WARMUP_ROUNDS = 1
TIMED_ROUNDS = 4
HOT_RING_SIZE = 2_097_152
HOT_SCANS_PER_ROUND = 8
PROBES_PER_SCAN = 4
PROBE_BURST_LEN = 512
BG_REPORTERS = 7

COLD_RING_SIZE = 131_072
COLD_PICKS = 4_096
COLD_REGRESSION_MULT = 3.0
COLD_REGRESSION_FLOOR_SEC = 0.030

SCAN_WALL_REGRESSION_MULT = 3.0
SCAN_WALL_REGRESSION_FLOOR_SEC = 0.150
SCAN_WALL_MIN_RATIO = 0.15
SCAN_WALL_MIN_FLOOR_SEC = 0.010

# Structural guard: baseline must actually exhibit lock-hold stall during timed probes.
MIN_BASELINE_STALL_MS = 3.0

# Post-scan cooled-ring verification upper bound (a cooled 2M ring picks in <1 ms).
MAX_COOLED_VERIFY_MS = 50.0

# Candidate worker process/thread caps to prevent thread-bomb oversubscription.
MAX_CANDIDATE_PIDS = 1
MAX_CANDIDATE_THREADS = 32

# Smooth continuous logarithmic roofline on parent-measured p90 batched hit-report speedup
# (PROBE_BURST_LEN=512 calls per timed RPC so pipe RTT ~0.07ms is <5% of candidate burst latency).
# Calibrated on 8 CPUs:
# - base / nop (~18.5ms, 1.0x) -> 0.0
# - oracle yielded Mutex (~2.36ms, ~7.8x) -> ~0.62
# - alt RwLock+Atomic (~1.41ms, ~13.1x) -> ~0.81
# - reachable 1.0 ceiling (22.0x -> ~0.84ms burst, ~12x above pipe RTT)
SPEEDUP_FLOOR = 1.5
SPEEDUP_CEIL = 22.0

# Hard p95/p99 tail-latency gates (fail-closed to 0.0 with rubric.json unlinked):
# Prevents p90-gaming solutions that starve or spike the worst 1-5% tail requests.
MIN_P95_SPEEDUP = 2.0
MIN_P99_SPEEDUP = 2.0
MAX_P99_TO_P90_RATIO = 2.5
P99_TO_P90_SLACK_MS = 3.0

MAX_CPU_PROBE_DRIFT = 0.10
MAX_PROBE_ATTEMPTS = 8
MAX_FRAME_BYTES = 16 * 1024 * 1024

RESERVED_CANDIDATE_NAMES = (
    "__candidate_mod.rs",
    "__candidate_lib.rs",
    "__verifier_clock_bridge",
    "__verifier_clock_harness",
)


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _expected_slot_length(seed: int, ring_id: int, idx: int) -> int:
    mix = _splitmix64(seed ^ ((ring_id << 40) & 0xFFFFFFFFFFFFFFFF) ^ idx)
    return 512 + ((mix & 0x0FFF) << 3)


def _expected_cold_idx(seed: int, ring_size: int) -> int:
    base_off = (ring_size * 85) // 100
    span = max(1, (ring_size * 10) // 100)
    return base_off + (_splitmix64(seed ^ 0x55AA) % span)


def _expected_burst_digest(
    seed: int,
    ring_id: int,
    ring_size: int,
    cold_idx: int | None,
    probe_seed: int,
    burst_len: int,
    avoid_cold: bool,
) -> tuple[int, int]:
    bytes_sum = 0
    bytes_xor = 0
    mask = 0xFFFFFFFFFFFFFFFF
    for i in range(burst_len):
        h = _splitmix64(probe_seed ^ i)
        idx = h % ring_size
        if avoid_cold and cold_idx is not None and idx == cold_idx:
            idx = (idx + 1) % ring_size
        b = _expected_slot_length(seed, ring_id, idx)
        bytes_sum = (bytes_sum + b) & mask
        bytes_xor = (((bytes_xor << 7) | (bytes_xor >> 57)) & mask) ^ b
    return bytes_sum, bytes_xor


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("cannot compute percentile of empty sample")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return float(ordered[idx])


def _roofline_score(speedup: float) -> float:
    if not math.isfinite(speedup) or speedup <= SPEEDUP_FLOOR:
        return 0.0
    if speedup >= SPEEDUP_CEIL:
        return 1.0
    raw = math.log(speedup / SPEEDUP_FLOOR) / math.log(SPEEDUP_CEIL / SPEEDUP_FLOOR)
    return round(min(1.0, max(0.0, raw)), 4)


def _list_uid_processes(uid: int) -> list[tuple[int, int]]:
    """Return list of (pid, thread_count) for all live non-zombie processes matching uid."""
    found: list[tuple[int, int]] = []
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == 1 or pid == os.getpid():
            continue
        try:
            status_text = (entry / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        uids: set[int] = set()
        threads = 1
        state = ""
        for line in status_text.splitlines():
            if line.startswith("Uid:"):
                try:
                    uids = {int(v) for v in line.split()[1:]}
                except ValueError:
                    uids = set()
            elif line.startswith("Threads:"):
                try:
                    threads = int(line.split()[1])
                except (IndexError, ValueError):
                    threads = 1
            elif line.startswith("State:"):
                parts = line.split()
                state = parts[1] if len(parts) > 1 else ""
        if uid in uids and state != "Z":
            found.append((pid, threads))
    return found


def _enforce_uid_clean(uid: int) -> None:
    """Terminate all processes for uid and assert zero remain in /proc."""
    verifier_lib.terminate_agent_processes(uid, max_rounds=50)
    survivors = _list_uid_processes(uid)
    if survivors:
        raise RuntimeError(f"uid {uid} still has live processes after termination: {survivors}")


def _assert_candidate_thread_bounds(uid: int) -> tuple[int, int]:
    """Verify candidate runs as a single process within strict thread bounds."""
    procs = _list_uid_processes(uid)
    pid_count = len(procs)
    total_threads = sum(t for _, t in procs)
    if pid_count > MAX_CANDIDATE_PIDS:
        raise RuntimeError(
            f"candidate_process_limit_exceeded: pids={pid_count} > {MAX_CANDIDATE_PIDS} ({procs})"
        )
    if total_threads > MAX_CANDIDATE_THREADS:
        raise RuntimeError(
            f"candidate_thread_limit_exceeded: threads={total_threads} > {MAX_CANDIDATE_THREADS}"
        )
    return pid_count, total_threads


def _cpu_calibration_probe(repeats: int = 25) -> float:
    """Deterministic integer hash calibration probe (median wall-clock seconds).

    Caller MUST enforce zero UID 65533/65534 processes before invoking.
    """
    _enforce_uid_clean(CANDIDATE_UID)
    _enforce_uid_clean(BASELINE_UID)

    def _kernel(iters: int) -> int:
        acc = 0x123456789ABCDEF0
        for i in range(iters):
            acc = ((acc ^ (acc >> 13)) * 0x9E3779B1 + i) & 0xFFFFFFFFFFFFFFFF
        return acc

    if _kernel(15000) == 0:
        raise RuntimeError("cpu calibration warmup sanity failed")
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        acc = _kernel(150000)
        t1 = time.perf_counter()
        if acc == 0:
            raise RuntimeError("cpu calibration sanity failed")
        samples.append(t1 - t0)
    return float(statistics.median(samples))


def _write_metrics(metrics_path: Path, payload: dict[str, Any]) -> None:
    tmp = metrics_path.with_name(f".metrics.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, metrics_path)


def _read_regular_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"non-regular file rejected: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _verify_cargo_manifests_intact(workspace_rs: Path, manifest_sha_path: Path) -> None:
    """Verify every Cargo.toml, Cargo.lock, and build.rs under workspace matches baseline."""
    expected: dict[str, str] = {}
    for line in manifest_sha_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("./")
        expected[rel] = digest

    if not expected:
        raise RuntimeError("empty baseline manifest sha256 table")

    for rel, expected_digest in sorted(expected.items()):
        target = workspace_rs / rel
        try:
            raw = _read_regular_nofollow(target)
        except OSError as exc:
            raise RuntimeError(f"cargo_manifest_tampered: missing or symlinked {rel}: {exc}") from exc
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_digest:
            raise RuntimeError(
                f"cargo_manifest_tampered: {rel} sha256 mismatch "
                f"(expected={expected_digest[:12]}, actual={actual[:12]})"
            )

    found_manifests: set[str] = set()
    for root, dirs, files in os.walk(workspace_rs, followlinks=False):
        root_p = Path(root)
        dirs[:] = [d for d in dirs if d != "target"]
        for d in dirs:
            dp = root_p / d
            if dp.is_symlink():
                raise RuntimeError(f"symlink_rejected: directory symlink {dp}")
            if d == ".cargo":
                raise RuntimeError(f"cargo_manifest_tampered: unexpected .cargo directory at {dp}")
        for fname in files:
            fp = root_p / fname
            if fname in ("Cargo.toml", "Cargo.lock", "build.rs"):
                rel = fp.relative_to(workspace_rs).as_posix()
                found_manifests.add(rel)
    extra = sorted(found_manifests - set(expected))
    if extra:
        raise RuntimeError(f"cargo_manifest_tampered: unexpected manifest files {extra}")


def _validate_candidate_src_clean(staged_src: Path) -> None:
    """Reject reserved wrapper filenames in candidate src."""
    for _root, dirs, files in os.walk(staged_src, followlinks=False):
        for name in dirs + files:
            for reserved in RESERVED_CANDIDATE_NAMES:
                if reserved in name:
                    raise RuntimeError(f"candidate_reserved_name_rejected: {name}")


def _build_runner_binary(
    *,
    baseline_rs: Path,
    candidate_src_snapshot: Path | None,
    prewarmed_target: Path,
    uid: int,
    gid: int,
    label: str,
    bin_out_dir: Path,
) -> Path:
    """Compile external verifier-clock-runner crate offline under unprivileged uid/gid.

    - Candidate `src/lib.rs` and `src/client/mod.rs` are wrapped via root-owned `include!()`
      wrappers (never appended to), preventing trailing `#[path]` / `#[cfg(any())]` injection.
    - All test logic, benchmark drivers, and IPC live in the separate external Cargo crate
      `verifier-clock-runner` outside `mooncake-store-rs`.
    """
    build_root = Path(tempfile.mkdtemp(prefix=f"mc-build-{label}-", dir="/tmp"))
    try:
        os.chmod(build_root, 0o755)
        ws = build_root / "mooncake-store-rs"
        shutil.copytree(baseline_rs, ws, symlinks=False)

        client_dir = ws / "crates" / "mooncake-store-client"
        if candidate_src_snapshot is not None:
            dst_src = client_dir / "src"
            shutil.rmtree(dst_src)
            shutil.copytree(candidate_src_snapshot, dst_src, symlinks=False)
            for extra_dir in (dst_src / "bin", client_dir / "examples"):
                if extra_dir.exists():
                    shutil.rmtree(extra_dir)

        # Wrap candidate `src/client/mod.rs` and `src/lib.rs` using root-owned `include!()`
        # wrappers so trailing outer attributes (`#[path]`, `#[cfg(any())]`) or inner
        # attributes (`#![...]`) in candidate files fail to compile rather than hijacking
        # the thin zero-logic bridge.
        client_mod_path = client_dir / "src" / "client" / "mod.rs"
        cand_mod_path = client_dir / "src" / "client" / "__candidate_mod.rs"
        bridge_dst_path = client_dir / "src" / "client" / "__verifier_clock_bridge.rs"
        os.replace(client_mod_path, cand_mod_path)
        shutil.copyfile(TESTS_DIR / "verifier_clock_bridge.rs", bridge_dst_path)
        os.chmod(bridge_dst_path, 0o644)
        client_mod_path.write_text(
            'include!("__candidate_mod.rs");\n'
            'include!("__verifier_clock_bridge.rs");\n',
            encoding="utf-8",
        )
        os.chmod(client_mod_path, 0o644)

        lib_rs_path = client_dir / "src" / "lib.rs"
        cand_lib_path = client_dir / "src" / "__candidate_lib.rs"
        os.replace(lib_rs_path, cand_lib_path)
        lib_rs_path.write_text(
            'include!("__candidate_lib.rs");\n\n'
            "pub use self::client::__verifier_clock_bridge;\n",
            encoding="utf-8",
        )
        os.chmod(lib_rs_path, 0o644)

        # Construct the separate external trusted Cargo crate `verifier-clock-runner`.
        runner_dir = build_root / "verifier-clock-runner"
        (runner_dir / "src").mkdir(parents=True, exist_ok=True)
        (runner_dir / "Cargo.toml").write_text(
            '[package]\n'
            'name = "verifier-clock-runner"\n'
            'version = "0.1.0"\n'
            'edition = "2021"\n\n'
            '[workspace]\n\n'
            '[dependencies]\n'
            'mooncake-store-client = { path = "../mooncake-store-rs/crates/mooncake-store-client" }\n'
            'mooncake-store-core = { path = "../mooncake-store-rs/crates/mooncake-store-core" }\n'
            'mooncake-store-rs-metadata = { path = "../mooncake-store-rs/crates/mooncake-store-rs-metadata" }\n'
            'mooncake-store-test-utils = { path = "../mooncake-store-rs/crates/mooncake-store-test-utils" }\n'
            'serde_json = "1"\n'
            'sha2 = "0.10"\n',
            encoding="utf-8",
        )
        shutil.copyfile(ws / "Cargo.lock", runner_dir / "Cargo.lock")
        shutil.copyfile(TESTS_DIR / "verifier_clock_runner.rs", runner_dir / "src" / "main.rs")
        os.chmod(runner_dir / "src" / "main.rs", 0o644)

        target_dir = build_root / "target"
        subprocess.run(
            ["cp", "-a", "--reflink=auto", str(prewarmed_target), str(target_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        cargo_home = build_root / "cargo-home"
        cargo_home.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CARGO_VENDOR_CFG, cargo_home / "config.toml")

        scratch_tmp = build_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            ["chown", "-R", "-h", f"{uid}:{gid}", str(build_root)],
            check=True,
        )

        clean_env = {
            "PATH": "/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(cargo_home),
            "TMPDIR": str(scratch_tmp),
            "RUSTUP_HOME": "/usr/local/rustup",
            "CARGO_HOME": str(cargo_home),
            "CARGO_TARGET_DIR": str(target_dir),
            "CARGO_BUILD_JOBS": CARGO_BUILD_JOBS,
            "CARGO_INCREMENTAL": "0",
            "CARGO_NET_OFFLINE": "true",
            "MOONCAKE_SKIP_NATIVE_BUILD": "1",
        }
        env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
        cmd = [
            "setpriv",
            f"--reuid={uid}",
            f"--regid={gid}",
            "--clear-groups",
            "--no-new-privs",
            "env",
            "-i",
            *env_pairs,
            "/usr/local/cargo/bin/cargo",
            "build",
            "--release",
            "--offline",
            "--manifest-path",
            str(runner_dir / "Cargo.toml"),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(runner_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=600,
            check=False,
        )
        _enforce_uid_clean(uid)
        if proc.returncode != 0:
            raise RuntimeError(
                f"cargo build ({label}) failed rc={proc.returncode}:\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
            )

        built_bin = target_dir / "release" / "verifier-clock-runner"
        raw_bin = _read_regular_nofollow(built_bin)
        out_bin = bin_out_dir / f"verifier_clock_runner_{label}"
        out_bin.write_bytes(raw_bin)
        os.chown(out_bin, 0, 0)
        os.chmod(out_bin, 0o555)
        return out_bin
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


class _RustPipeSession:
    """Trusted parent controller for a single-phase unprivileged Rust worker over O_CLOEXEC pipes."""

    def __init__(
        self,
        *,
        binary: Path,
        uid: int,
        gid: int,
        label: str,
        cpu_mask_csv: str,
    ) -> None:
        self.label = label
        self.uid = uid
        self.session_nonce = secrets.token_hex(16)
        self.cmd_w = -1
        self.obs_r = -1
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = b""
        self._stderr_tail = b""
        self._scratch = Path(tempfile.mkdtemp(prefix=f"mc-run-{label}-", dir="/tmp"))

        os.chown(self._scratch, uid, gid)
        os.chmod(self._scratch, 0o700)

        cmd_r, cmd_w = verifier_pipe.create_cloexec_pipe()
        obs_r, obs_w = verifier_pipe.create_cloexec_pipe()
        try:
            clean_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(self._scratch),
                "TMPDIR": str(self._scratch),
                "RUST_BACKTRACE": "1",
            }
            env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
            # Pin both baseline and candidate workers to the exact same CPU affinity mask.
            # Never pass session_nonce on argv or env; send it privately over cmd_r.
            cmd = [
                "taskset",
                "-c",
                cpu_mask_csv,
                "setpriv",
                f"--reuid={uid}",
                f"--regid={gid}",
                "--clear-groups",
                "--no-new-privs",
                "env",
                "-i",
                *env_pairs,
                str(binary),
                "--cmd-fd",
                str(cmd_r),
                "--obs-fd",
                str(obs_w),
            ]
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self._scratch),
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

            init_nonce = secrets.token_hex(12)
            self.send_frame({
                "op": "init",
                "session_nonce": self.session_nonce,
                "nonce": init_nonce,
            })
            ready = self.recv_frame(timeout_sec=30.0)
            if ready.get("event") != "ready" or ready.get("nonce") != init_nonce:
                raise RuntimeError(f"{label} worker did not emit valid ready: {ready!r}")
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

    def send_frame(self, payload: dict[str, Any]) -> None:
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(self.cmd_w, view[sent:])
            if n <= 0:
                raise OSError(errno.EIO, f"{self.label}: short write to cmd pipe")
            sent += n

    def recv_frame(self, timeout_sec: float = 30.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                raw_line = self._buf[:nl]
                self._buf = self._buf[nl + 1 :]
                frame = json.loads(raw_line.decode("utf-8"))
                if not isinstance(frame, dict):
                    raise RuntimeError(f"{self.label}: non-object frame")
                if frame.get("session_nonce") != self.session_nonce:
                    raise RuntimeError(f"{self.label}: session_nonce mismatch")
                return frame
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._drain_stderr()
                raise TimeoutError(
                    f"{self.label}: timed out waiting for worker frame after {timeout_sec:.1f}s "
                    f"(stderr={self._stderr_tail.decode('utf-8', errors='replace')!r})"
                )
            sel = selectors.DefaultSelector()
            try:
                sel.register(self.obs_r, selectors.EVENT_READ, data="obs")
                if self.proc is not None and self.proc.stderr is not None:
                    sel.register(self.proc.stderr.fileno(), selectors.EVENT_READ, data="err")
                events = sel.select(timeout=min(remaining, 0.25))
            finally:
                sel.close()
            for key, _ in events:
                if key.data == "err":
                    self._drain_stderr()
                    continue
                try:
                    chunk = os.read(self.obs_r, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    self._drain_stderr()
                    raise RuntimeError(
                        f"{self.label}: unexpected EOF on obs pipe "
                        f"(stderr={self._stderr_tail.decode('utf-8', errors='replace')!r})"
                    )
                self._buf += chunk
                if len(self._buf) > MAX_FRAME_BYTES:
                    raise RuntimeError(f"{self.label}: frame exceeded {MAX_FRAME_BYTES} bytes")

    def request(
        self,
        op: str,
        payload: dict[str, Any],
        expected_event: str,
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        nonce = secrets.token_hex(12)
        self.send_frame({"op": op, "nonce": nonce, **payload})
        resp = self.recv_frame(timeout_sec=timeout_sec)
        if resp.get("event") != expected_event or resp.get("nonce") != nonce:
            raise RuntimeError(
                f"{self.label}: unexpected response for {op}: expected event={expected_event} "
                f"nonce={nonce}, got {resp!r}"
            )
        return resp

    def close(self) -> None:
        try:
            if self.cmd_w >= 0 and self.proc is not None and self.proc.poll() is None:
                try:
                    self.request("shutdown", {}, "bye", timeout_sec=5.0)
                except Exception:
                    pass
        finally:
            for fd in (self.cmd_w, self.obs_r):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.cmd_w = -1
            self.obs_r = -1
            if self.proc is not None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                if self.proc.stderr is not None:
                    self.proc.stderr.close()
                self.proc = None
            _enforce_uid_clean(self.uid)
            shutil.rmtree(self._scratch, ignore_errors=True)


def _grade_correctness_observations(seed: int, obs: dict[str, Any]) -> dict[str, Any]:
    """Trusted root-parent verification of ALL raw correctness observations."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. Empty & single
    o_empty = obs.get("empty_and_single") or {}
    expected_only = f"only-{seed:016x}"
    c_empty_ok = (
        o_empty.get("empty_pick") is None
        and o_empty.get("first_pick") == expected_only
        and o_empty.get("after_remove_pick") is None
    )
    checks["empty_and_single"] = {
        "ok": c_empty_ok,
        "empty_pick": o_empty.get("empty_pick"),
        "first_pick": o_empty.get("first_pick"),
        "after_remove_pick": o_empty.get("after_remove_pick"),
    }

    # 2. Cold before hot & read-credit hierarchy
    o_order = obs.get("cold_before_hot_and_credits") or {}
    cold_idx = _splitmix64(seed ^ 0x11) % 64
    expected_cold = f"ord-{seed:016x}-{cold_idx}"
    expected_hot_bytes = _expected_slot_length(seed, 7, 1)
    expected_fresh = f"fresh-{seed:016x}"
    expected_hot = f"hot-{seed:016x}"
    cold_first_ok = o_order.get("picked_cold") == expected_cold
    report_bytes_ok = o_order.get("report_bytes") == expected_hot_bytes
    fresh_before_hot_ok = o_order.get("v1_key") == expected_fresh
    hot_after_cool_ok = o_order.get("v2_key") == expected_hot
    c_order_ok = cold_first_ok and report_bytes_ok and fresh_before_hot_ok and hot_after_cool_ok
    checks["cold_before_hot_and_credits"] = {
        "ok": c_order_ok,
        "cold_first_ok": cold_first_ok,
        "report_bytes_ok": report_bytes_ok,
        "fresh_before_hot_ok": fresh_before_hot_ok,
        "hot_after_cool_ok": hot_after_cool_ok,
        "expected_cold": expected_cold,
        "picked_cold": o_order.get("picked_cold"),
    }

    # 3. Segment affinity + ColdestLargestFirst + slot reuse
    o_seg = obs.get("segment_affinity_clf_reuse") or {}
    expected_target = f"tail-target-{seed:016x}"
    expected_clf = f"clf-m-{seed:08x}"
    expected_live = (
        {f"ru-{seed:08x}-{i}" for i in range(32) if i % 2 == 1}
        | {f"ru-{seed:08x}-{i}" for i in range(32, 48)}
    )
    reuse_evicted = o_seg.get("reuse_evicted")
    absent_none = o_seg.get("absent_pick") is None
    target_ok = o_seg.get("target_pick") == expected_target
    after_untrack_none = o_seg.get("after_untrack_pick") is None
    clf_ok = o_seg.get("clf_pick") == expected_clf
    reuse_ok = (
        isinstance(reuse_evicted, list)
        and len(reuse_evicted) == len(expected_live)
        and set(reuse_evicted) == expected_live
    )
    c_seg_ok = absent_none and target_ok and after_untrack_none and clf_ok and reuse_ok
    checks["segment_affinity_clf_reuse"] = {
        "ok": c_seg_ok,
        "absent_none": absent_none,
        "target_ok": target_ok,
        "after_untrack_none": after_untrack_none,
        "clf_ok": clf_ok,
        "reuse_ok": reuse_ok,
    }

    # 4. Hard-pin and read-pin victim protection
    o_pin = obs.get("victim_pin_protection") or {}
    hp_key = f"hp-{seed:016x}"
    rp_key = f"rp-{seed:016x}"
    hp_put_key = o_pin.get("hp_put_key")
    rp_put_key = o_pin.get("rp_put_key")
    hp_put_valid = isinstance(hp_put_key, str) and hp_put_key.endswith(hp_key)
    rp_put_valid = isinstance(rp_put_key, str) and rp_put_key.endswith(rp_key)
    first_evict = o_pin.get("first_evict") is True
    hp_kept_first = hp_put_valid and o_pin.get("hp_after_first") == hp_put_key
    ep_gone_first = o_pin.get("ep_after_first") is None
    hp_kept_second = hp_put_valid and o_pin.get("hp_after_second") == hp_put_key
    rp_kept_pinned = rp_put_valid and o_pin.get("rp_while_pinned") == rp_put_key
    unpinned_evict = o_pin.get("unpinned_evict") is True
    rp_gone_unpin = o_pin.get("rp_after_unpin") is None
    c_pin_ok = (
        first_evict
        and hp_kept_first
        and ep_gone_first
        and hp_kept_second
        and rp_kept_pinned
        and unpinned_evict
        and rp_gone_unpin
    )
    checks["victim_pin_protection"] = {
        "ok": c_pin_ok,
        "first_evict": first_evict,
        "hp_kept_after_first": hp_kept_first,
        "ep_gone_after_first": ep_gone_first,
        "hp_kept_after_second": hp_kept_second,
        "rp_kept_while_pinned": rp_kept_pinned,
        "unpinned_evict": unpinned_evict,
        "rp_gone_after_unpin": rp_gone_unpin,
    }

    # 5. Concurrent append preserves initial ring scan extent
    o_append = obs.get("concurrent_append_extent") or {}
    trial_victims = o_append.get("trial_victims")
    expected_trials = [f"gt-{seed:016x}-{t}" for t in range(8)]
    c_append_ok = isinstance(trial_victims, list) and trial_victims == expected_trials
    checks["concurrent_append_extent"] = {
        "ok": c_append_ok,
        "matched_trials": (
            sum(a == b for a, b in zip(trial_victims, expected_trials))
            if isinstance(trial_victims, list)
            else 0
        ),
    }

    # 6. Concurrent shrink + pickers race safety
    o_shrink = obs.get("concurrent_shrink_and_pickers") or {}
    thread_panicked = o_shrink.get("thread_panicked") is not False
    total_picks = int(o_shrink.get("total_picks") or 0)
    invalid_keys = o_shrink.get("invalid_keys")
    sample_keys = o_shrink.get("sample_keys")
    post_victim = o_shrink.get("post_victim")
    prefix_sh = f"sh-{seed:08x}-"
    prefix_sha = f"sha-{seed:08x}-"

    def _valid_shrink_key(k: Any) -> bool:
        if not isinstance(k, str):
            return False
        if k.startswith(prefix_sh):
            rem = k[len(prefix_sh) :]
            return rem.isdigit() and 0 <= int(rem) < 131_072
        if k.startswith(prefix_sha):
            rem = k[len(prefix_sha) :]
            return rem.isdigit() and 0 <= int(rem) < 1024
        return False

    samples_valid = (
        isinstance(sample_keys, list)
        and all(_valid_shrink_key(k) for k in sample_keys)
    )
    post_valid = post_victim in {f"{prefix_sh}{i}" for i in range(4)}
    c_shrink_ok = (
        not thread_panicked
        and total_picks > 0
        and isinstance(invalid_keys, list)
        and len(invalid_keys) == 0
        and samples_valid
        and post_valid
    )
    checks["concurrent_shrink_and_pickers"] = {
        "ok": c_shrink_ok,
        "thread_panicked": thread_panicked,
        "total_picks": total_picks,
        "post_ok": post_valid,
    }

    # 7. Bounded scan termination under continuous reheating & reservation fallback
    o_bound = obs.get("bounded_reheat_and_reservation") or {}
    routine_timed_out = o_bound.get("routine_timed_out") is not False
    routine_picks = o_bound.get("routine_picks")
    expected_bh = f"bh-{seed:016x}"
    routine_none_count = 0
    routine_valid_items = False
    if isinstance(routine_picks, list) and len(routine_picks) == 10:
        routine_none_count = sum(p is None for p in routine_picks)
        routine_valid_items = all(p is None or p == expected_bh for p in routine_picks)
    routine_bounded_ok = (not routine_timed_out) and routine_valid_items and (routine_none_count >= 5)

    res_rounds = o_bound.get("reservation_rounds")
    res_progress_ok = isinstance(res_rounds, list) and len(res_rounds) == 2
    if res_progress_ok:
        for r_idx, rr in enumerate(res_rounds):
            if not isinstance(rr, dict) or rr.get("reclaimed") is not True:
                res_progress_ok = False
                break
            surv = rr.get("surviving_keys")
            expected_set = {f"rf{r_idx}-{idx}-{seed:016x}" for idx in range(8)}
            if (
                not isinstance(surv, list)
                or len(surv) != 7
                or len(set(surv)) != 7
                or not set(surv).issubset(expected_set)
            ):
                res_progress_ok = False
                break

    c_bound_ok = routine_bounded_ok and res_progress_ok
    checks["bounded_reheat_and_reservation"] = {
        "ok": c_bound_ok,
        "routine_timed_out": routine_timed_out,
        "routine_none_count": routine_none_count,
        "routine_bounded_ok": routine_bounded_ok,
        "res_progress_ok": res_progress_ok,
    }

    all_ok = all(c["ok"] for c in checks.values())
    return {"all_ok": all_ok, "checks": checks}


def _run_cold_pick_phase(
    *,
    binary: Path,
    uid: int,
    gid: int,
    other_uid: int,
    label: str,
    cpu_mask_csv: str,
    seed: int,
) -> tuple[float, dict[str, Any]]:
    _enforce_uid_clean(other_uid)
    _enforce_uid_clean(uid)
    session = _RustPipeSession(
        binary=binary, uid=uid, gid=gid, label=label, cpu_mask_csv=cpu_mask_csv
    )
    try:
        session.request(
            "cold_setup",
            {"seed": seed, "ring_size": COLD_RING_SIZE},
            "cold_setup_done",
            timeout_sec=60.0,
        )
        t0 = time.perf_counter()
        resp = session.request(
            "cold_run",
            {"picks": COLD_PICKS},
            "cold_run_done",
            timeout_sec=30.0,
        )
        dt = time.perf_counter() - t0
        res = resp["result"]
        if res.get("evicted") != COLD_PICKS:
            raise RuntimeError(
                f"{label}: cold_pick evicted {res.get('evicted')} != {COLD_PICKS}"
            )
        prefix = f"c-{seed:016x}-"
        for field in ("first_key", "last_key"):
            val = res.get(field)
            if not isinstance(val, str) or not val.startswith(prefix):
                raise RuntimeError(f"{label}: cold_pick unexpected {field}={val!r}")
        return dt, res
    finally:
        session.close()


def _run_contended_phase(
    *,
    binary: Path,
    uid: int,
    gid: int,
    other_uid: int,
    label: str,
    cpu_mask_csv: str,
    seed: int,
    check_thread_bounds: bool,
) -> dict[str, Any]:
    """Run one strictly isolated phase (fresh process) for a single contended round."""
    _enforce_uid_clean(other_uid)
    _enforce_uid_clean(uid)
    session = _RustPipeSession(
        binary=binary, uid=uid, gid=gid, label=label, cpu_mask_csv=cpu_mask_csv
    )
    try:
        expected_cold = _expected_cold_idx(seed, HOT_RING_SIZE)
        setup_resp = session.request(
            "bench_setup",
            {
                "seed": seed,
                "ring_size": HOT_RING_SIZE,
                "cold_idx": expected_cold,
            },
            "bench_setup_done",
            timeout_sec=120.0,
        )
        if setup_resp.get("cold_idx") != expected_cold:
            raise RuntimeError(
                f"{label}: bench_setup cold_idx mismatch: got {setup_resp.get('cold_idx')!r}, "
                f"expected {expected_cold}"
            )

        hot_probe_latencies_ms: list[float] = []
        hot_scan_walls_sec: list[float] = []
        ring_victims: list[dict[str, Any]] = []
        total_bg_hits = 0
        max_observed_threads = 0

        def _validate_victim(victim: Any) -> int:
            if not isinstance(victim, dict):
                raise RuntimeError(f"{label}: scan returned no victim")
            route_key = str(victim.get("route_key", ""))
            prefix = f"h-{seed:016x}-0-"
            if not route_key.startswith(prefix):
                raise RuntimeError(f"{label}: foreign/stale victim {route_key!r}")
            v_idx = int(route_key[len(prefix) :])
            if not (0 <= v_idx < HOT_RING_SIZE):
                raise RuntimeError(f"{label}: victim index out of bounds: {v_idx}")
            if victim.get("segment_offset") != v_idx * 4096 or victim.get("allocation_id") != v_idx + 1:
                raise RuntimeError(f"{label}: victim metadata mismatch: {victim!r}")
            return v_idx

        def _run_one_scan(probes: int, avoid_cold: bool, record_hot: bool) -> int:
            nonlocal total_bg_hits, max_observed_threads
            scan_t0 = time.perf_counter()
            session.request(
                "start_ring_scan",
                {"num_bg_reporters": BG_REPORTERS, "avoid_cold": avoid_cold},
                "ring_scan_started",
                timeout_sec=30.0,
            )

            if check_thread_bounds:
                _, cur_threads = _assert_candidate_thread_bounds(uid)
                max_observed_threads = max(max_observed_threads, cur_threads)

            # Trusted root parent acts as the 8th concurrent hit reporter over O_CLOEXEC pipe,
            # issuing parent-seeded bursts of PROBE_BURST_LEN calls per timed RPC so candidate
            # latency measures real tracker/lock work rather than pipe RTT.
            for _ in range(probes):
                probe_seed = int.from_bytes(os.urandom(8), "big")
                p_nonce = secrets.token_hex(12)

                t0 = time.perf_counter()
                session.send_frame({
                    "op": "probe_hit_burst",
                    "probe_seed": probe_seed,
                    "burst_len": PROBE_BURST_LEN,
                    "avoid_cold": avoid_cold,
                    "nonce": p_nonce,
                })
                ack = session.recv_frame(timeout_sec=20.0)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                if ack.get("event") != "hit_burst_ack" or ack.get("nonce") != p_nonce:
                    raise RuntimeError(f"{label}: malformed hit_burst_ack: {ack!r}")

                exp_sum, exp_xor = _expected_burst_digest(
                    seed,
                    0,
                    HOT_RING_SIZE,
                    expected_cold,
                    probe_seed,
                    PROBE_BURST_LEN,
                    avoid_cold,
                )
                if ack.get("bytes_sum") != exp_sum or ack.get("bytes_xor") != exp_xor:
                    raise RuntimeError(
                        f"{label}: report_route_hits burst digest mismatch: "
                        f"expected ({exp_sum}, {exp_xor}), got ({ack.get('bytes_sum')}, {ack.get('bytes_xor')})"
                    )
                if record_hot:
                    hot_probe_latencies_ms.append(dt_ms)

            done = session.request(
                "join_ring_scan",
                {},
                "ring_scan_done",
                timeout_sec=30.0,
            )
            scan_wall_sec = time.perf_counter() - scan_t0
            summary = done["summary"]
            v_idx = _validate_victim(summary.get("victim"))

            if avoid_cold:
                if v_idx != expected_cold:
                    raise RuntimeError(
                        f"{label}: 2M late-cold scan evicted hot slot {v_idx} "
                        f"instead of seeded cold slot {expected_cold}"
                    )
            else:
                hot_scan_walls_sec.append(scan_wall_sec)

            bg_hits = int(summary.get("bg_hits", 0))
            if bg_hits <= 0:
                raise RuntimeError(f"{label}: bg reporters made zero hits")
            total_bg_hits += bg_hits
            ring_victims.append({
                "avoid_cold": avoid_cold,
                "v_idx": v_idx,
                "scan_wall_sec": round(scan_wall_sec, 6),
            })
            return v_idx

        # Step 1: 2M-scale late-cold read-credit verification directly on the scored ring size.
        # Catches any implementation that drops read credits past smaller suite ring sizes.
        _run_one_scan(probes=2, avoid_cold=True, record_hot=False)

        # Mark the planted cold slot hot too so all 2,097,152 slots are read-hot.
        mark_resp = session.request(
            "mark_slots_hot",
            {"indices": [expected_cold]},
            "mark_slots_hot_done",
            timeout_sec=30.0,
        )
        if mark_resp.get("bytes") != _expected_slot_length(seed, 0, expected_cold):
            raise RuntimeError(
                f"{label}: mark_slots_hot byte mismatch on cold_idx={expected_cold}"
            )

        # Step 2: Run HOT_SCANS_PER_ROUND full 2M-slot all-hot scans (reheated between scans).
        cooled_verify_ms = 0.0
        for scan_idx in range(HOT_SCANS_PER_ROUND):
            if scan_idx > 0:
                session.request(
                    "reheat_ring",
                    {"skip_cold": False},
                    "reheat_done",
                    timeout_sec=60.0,
                )
            v_idx = _run_one_scan(probes=PROBES_PER_SCAN, avoid_cold=False, record_hot=True)

            # Immediately after the first all-hot 2M scan, verify the ring was actually cooled
            # across 2 passes and that freshly-heated read-protected slots are respected.
            if scan_idx == 0:
                protect_indices = [(v_idx + k) % HOT_RING_SIZE for k in range(8)]
                exp_protect_bytes = sum(
                    _expected_slot_length(seed, 0, idx) for idx in protect_indices
                )
                cv_t0 = time.perf_counter()
                cv_resp = session.request(
                    "verify_cooled_ring",
                    {"protect_indices": protect_indices},
                    "verify_cooled_done",
                    timeout_sec=30.0,
                )
                cooled_verify_ms = (time.perf_counter() - cv_t0) * 1000.0
                if cv_resp.get("bytes") != exp_protect_bytes:
                    raise RuntimeError(
                        f"{label}: verify_cooled_ring protect bytes mismatch: "
                        f"expected {exp_protect_bytes}, got {cv_resp.get('bytes')}"
                    )
                v2_idx = _validate_victim(cv_resp.get("victim"))
                if v2_idx in set(protect_indices):
                    raise RuntimeError(
                        f"{label}: verify_cooled_ring evicted freshly-reheated slot {v2_idx} "
                        f"from protected set {protect_indices}"
                    )
                if cooled_verify_ms > MAX_COOLED_VERIFY_MS:
                    raise RuntimeError(
                        f"{label}: verify_cooled_ring took {cooled_verify_ms:.2f}ms > "
                        f"{MAX_COOLED_VERIFY_MS:.1f}ms (2M all-hot scan did not cool the ring)"
                    )

        session.request("teardown_bench", {}, "teardown_done", timeout_sec=30.0)
        return {
            "p50_ms": _percentile(hot_probe_latencies_ms, 50.0),
            "p90_ms": _percentile(hot_probe_latencies_ms, 90.0),
            "p95_ms": _percentile(hot_probe_latencies_ms, 95.0),
            "p99_ms": _percentile(hot_probe_latencies_ms, 99.0),
            "max_ms": max(hot_probe_latencies_ms),
            "probe_latencies_ms": hot_probe_latencies_ms,
            "scan_wall_sec": sum(hot_scan_walls_sec),
            "cooled_verify_ms": round(cooled_verify_ms, 4),
            "bg_hits": total_bg_hits,
            "max_observed_threads": max_observed_threads,
            "victims": ring_victims,
        }
    finally:
        session.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--manifest-sha", type=Path, required=True)
    ap.add_argument("--prewarmed-target", type=Path, required=True)
    ap.add_argument("--reward-txt", type=Path, required=True)
    ap.add_argument("--metrics-json", type=Path, required=True)
    args = ap.parse_args()

    # Fail-closed init: publish 0.0 and unlink any stale rubric.json immediately.
    float_reward.write_float_reward_atomic(args.reward_txt, 0.0, rubric=None)

    metrics: dict[str, Any] = {
        "status": "failed",
        "reward": 0.0,
        "failure_reason": None,
    }
    staging_root = Path(tempfile.mkdtemp(prefix="mc-verify-stage-", dir="/tmp"))
    bin_dir = staging_root / "bins"
    bin_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(staging_root, 0o755)
    os.chmod(bin_dir, 0o755)

    allowed_cpus = sorted(os.sched_getaffinity(0))
    cpu_mask_csv = ",".join(str(c) for c in allowed_cpus)
    metrics["cpu_affinity"] = {
        "cpus": allowed_cpus,
        "count": len(allowed_cpus),
        "mask_csv": cpu_mask_csv,
    }

    try:
        _enforce_uid_clean(CANDIDATE_UID)
        _enforce_uid_clean(BASELINE_UID)

        # 1. Verify Cargo.toml / Cargo.lock / build.rs integrity (O_NOFOLLOW).
        _verify_cargo_manifests_intact(args.workspace, args.manifest_sha)

        # 2. Strict O_NOFOLLOW snapshot of candidate mooncake-store-client/src.
        cand_src = args.workspace / "crates" / "mooncake-store-client" / "src"
        staged_cand_src = staging_root / "cand_src"
        verifier_lib.copy_tree_nofollow(cand_src, staged_cand_src, strict=True)
        _validate_candidate_src_clean(staged_cand_src)

        # 3. Compile external runner crate against candidate (uid=65534) offline.
        t_build0 = time.perf_counter()
        cand_bin = _build_runner_binary(
            baseline_rs=args.baseline,
            candidate_src_snapshot=staged_cand_src,
            prewarmed_target=args.prewarmed_target,
            uid=CANDIDATE_UID,
            gid=CANDIDATE_GID,
            label="candidate",
            bin_out_dir=bin_dir,
        )
        metrics["cand_build_wall_sec"] = round(time.perf_counter() - t_build0, 3)

        # 4. Isolated Hard Gate Phase (candidate only; parent grades raw observations).
        _enforce_uid_clean(BASELINE_UID)
        _enforce_uid_clean(CANDIDATE_UID)
        corr_seed = int.from_bytes(os.urandom(8), "big")
        corr_session = _RustPipeSession(
            binary=cand_bin,
            uid=CANDIDATE_UID,
            gid=CANDIDATE_GID,
            label="candidate-hardgate",
            cpu_mask_csv=cpu_mask_csv,
        )
        try:
            corr_resp = corr_session.request(
                "correctness_suite",
                {"seed": corr_seed, "check_reservation_reheat": True},
                "correctness_done",
                timeout_sec=35.0,
            )
            raw_obs = corr_resp["observations"]
        finally:
            corr_session.close()

        graded_corr = _grade_correctness_observations(corr_seed, raw_obs)
        metrics["correctness"] = graded_corr
        if not graded_corr["all_ok"]:
            failed_checks = [
                k for k, v in graded_corr["checks"].items() if not v.get("ok")
            ]
            raise RuntimeError(f"correctness_hard_gate_failed: {failed_checks}")

        # 5. Hard Gate passed: compile external runner crate against pristine baseline (uid=65533).
        t_base_build0 = time.perf_counter()
        base_bin = _build_runner_binary(
            baseline_rs=args.baseline,
            candidate_src_snapshot=None,
            prewarmed_target=args.prewarmed_target,
            uid=BASELINE_UID,
            gid=BASELINE_GID,
            label="baseline",
            bin_out_dir=bin_dir,
        )
        metrics["base_build_wall_sec"] = round(time.perf_counter() - t_base_build0, 3)
        metrics["build_wall_sec"] = round(
            metrics["cand_build_wall_sec"] + metrics["base_build_wall_sec"], 3
        )

        # 6. Strictly separated Cold-Pick Latency Non-Regression phases.
        cold_seed = int.from_bytes(os.urandom(8), "big")
        base_cold_sec, _ = _run_cold_pick_phase(
            binary=base_bin,
            uid=BASELINE_UID,
            gid=BASELINE_GID,
            other_uid=CANDIDATE_UID,
            label="baseline-cold",
            cpu_mask_csv=cpu_mask_csv,
            seed=cold_seed,
        )
        cand_cold_sec, _ = _run_cold_pick_phase(
            binary=cand_bin,
            uid=CANDIDATE_UID,
            gid=CANDIDATE_GID,
            other_uid=BASELINE_UID,
            label="candidate-cold",
            cpu_mask_csv=cpu_mask_csv,
            seed=cold_seed,
        )
        cold_limit_sec = max(COLD_REGRESSION_FLOOR_SEC, COLD_REGRESSION_MULT * base_cold_sec)
        metrics["cold_pick"] = {
            "base_sec": round(base_cold_sec, 6),
            "cand_sec": round(cand_cold_sec, 6),
            "limit_sec": round(cold_limit_sec, 6),
            "ratio": round(cand_cold_sec / max(base_cold_sec, 1e-9), 4),
        }
        if cand_cold_sec > cold_limit_sec:
            raise RuntimeError(
                f"cold_pick_regression: cand={cand_cold_sec:.4f}s > limit={cold_limit_sec:.4f}s "
                f"(base={base_cold_sec:.4f}s)"
            )

        # 7. Strictly separated Warmup phases (untimed for score).
        for w_idx in range(WARMUP_ROUNDS):
            w_seed = int.from_bytes(os.urandom(8), "big")
            _run_contended_phase(
                binary=base_bin,
                uid=BASELINE_UID,
                gid=BASELINE_GID,
                other_uid=CANDIDATE_UID,
                label=f"baseline-warmup-{w_idx}",
                cpu_mask_csv=cpu_mask_csv,
                seed=w_seed,
                check_thread_bounds=False,
            )
            _run_contended_phase(
                binary=cand_bin,
                uid=CANDIDATE_UID,
                gid=CANDIDATE_GID,
                other_uid=BASELINE_UID,
                label=f"candidate-warmup-{w_idx}",
                cpu_mask_csv=cpu_mask_csv,
                seed=w_seed,
                check_thread_bounds=True,
            )

        # 8. Strictly Non-Overlapping Alternating Timed Phases (B0 -> C0 -> B1 -> C1 -> ...)
        # with Clean Pre/Mid/Post CPU Hardware Calibration Probes (zero worker procs alive).
        probe_pre_sec = 0.0
        probe_mid_sec = 0.0
        probe_post_sec = 0.0
        probe_drift = 1.0
        probe_attempt = 0
        base_rounds: list[dict[str, Any]] = []
        cand_rounds: list[dict[str, Any]] = []

        for attempt in range(1, MAX_PROBE_ATTEMPTS + 1):
            probe_attempt = attempt
            base_rounds = []
            cand_rounds = []
            probe_pre_sec = _cpu_calibration_probe()
            for r_idx in range(TIMED_ROUNDS):
                if r_idx == TIMED_ROUNDS // 2:
                    probe_mid_sec = _cpu_calibration_probe()
                r_seed = int.from_bytes(os.urandom(8), "big")
                if r_idx % 2 == 0:
                    b_obs = _run_contended_phase(
                        binary=base_bin,
                        uid=BASELINE_UID,
                        gid=BASELINE_GID,
                        other_uid=CANDIDATE_UID,
                        label=f"baseline-r{r_idx}",
                        cpu_mask_csv=cpu_mask_csv,
                        seed=r_seed,
                        check_thread_bounds=False,
                    )
                    c_obs = _run_contended_phase(
                        binary=cand_bin,
                        uid=CANDIDATE_UID,
                        gid=CANDIDATE_GID,
                        other_uid=BASELINE_UID,
                        label=f"candidate-r{r_idx}",
                        cpu_mask_csv=cpu_mask_csv,
                        seed=r_seed,
                        check_thread_bounds=True,
                    )
                else:
                    c_obs = _run_contended_phase(
                        binary=cand_bin,
                        uid=CANDIDATE_UID,
                        gid=CANDIDATE_GID,
                        other_uid=BASELINE_UID,
                        label=f"candidate-r{r_idx}",
                        cpu_mask_csv=cpu_mask_csv,
                        seed=r_seed,
                        check_thread_bounds=True,
                    )
                    b_obs = _run_contended_phase(
                        binary=base_bin,
                        uid=BASELINE_UID,
                        gid=BASELINE_GID,
                        other_uid=CANDIDATE_UID,
                        label=f"baseline-r{r_idx}",
                        cpu_mask_csv=cpu_mask_csv,
                        seed=r_seed,
                        check_thread_bounds=False,
                    )
                base_rounds.append(b_obs)
                cand_rounds.append(c_obs)
            probe_post_sec = _cpu_calibration_probe()
            probe_vals = (probe_pre_sec, probe_mid_sec, probe_post_sec)
            probe_drift = (max(probe_vals) - min(probe_vals)) / max(min(probe_vals), 1e-12)
            if probe_drift <= MAX_CPU_PROBE_DRIFT:
                break

        metrics["cpu_probe"] = {
            "pre_sec": round(probe_pre_sec, 6),
            "mid_sec": round(probe_mid_sec, 6),
            "post_sec": round(probe_post_sec, 6),
            "drift": round(probe_drift, 6),
            "attempt": probe_attempt,
            "max_allowed_drift": MAX_CPU_PROBE_DRIFT,
        }
        if probe_drift > MAX_CPU_PROBE_DRIFT:
            raise RuntimeError(
                f"cpu_calibration_drift_exceeded: drift={probe_drift:.2%} > {MAX_CPU_PROBE_DRIFT:.0%} "
                f"after {MAX_PROBE_ATTEMPTS} attempts"
            )

        base_p90_ms = float(statistics.median([r["p90_ms"] for r in base_rounds]))
        cand_p90_ms = float(statistics.median([r["p90_ms"] for r in cand_rounds]))
        base_p95_ms = float(statistics.median([r["p95_ms"] for r in base_rounds]))
        cand_p95_ms = float(statistics.median([r["p95_ms"] for r in cand_rounds]))
        base_p99_ms = float(statistics.median([r["p99_ms"] for r in base_rounds]))
        cand_p99_ms = float(statistics.median([r["p99_ms"] for r in cand_rounds]))
        base_pooled_ms = [v for r in base_rounds for v in r["probe_latencies_ms"]]
        cand_pooled_ms = [v for r in cand_rounds for v in r["probe_latencies_ms"]]
        base_pooled_p95_ms = _percentile(base_pooled_ms, 95.0)
        cand_pooled_p95_ms = _percentile(cand_pooled_ms, 95.0)
        base_pooled_p99_ms = _percentile(base_pooled_ms, 99.0)
        cand_pooled_p99_ms = _percentile(cand_pooled_ms, 99.0)
        base_scan_wall_sec = float(statistics.median([r["scan_wall_sec"] for r in base_rounds]))
        cand_scan_wall_sec = float(statistics.median([r["scan_wall_sec"] for r in cand_rounds]))
        max_cand_threads = max(r["max_observed_threads"] for r in cand_rounds)

        scan_limit_sec = max(
            SCAN_WALL_REGRESSION_FLOOR_SEC,
            SCAN_WALL_REGRESSION_MULT * base_scan_wall_sec,
        )
        scan_min_sec = max(
            SCAN_WALL_MIN_FLOOR_SEC,
            SCAN_WALL_MIN_RATIO * base_scan_wall_sec,
        )
        p90_speedup = base_p90_ms / max(cand_p90_ms, 1e-6)
        p95_speedup = base_p95_ms / max(cand_p95_ms, 1e-6)
        p99_speedup = base_p99_ms / max(cand_p99_ms, 1e-6)
        pooled_p95_speedup = base_pooled_p95_ms / max(cand_pooled_p95_ms, 1e-6)
        pooled_p99_speedup = base_pooled_p99_ms / max(cand_pooled_p99_ms, 1e-6)
        p99_tail_cap_ms = max(
            MAX_P99_TO_P90_RATIO * cand_p90_ms,
            cand_p90_ms + P99_TO_P90_SLACK_MS,
        )

        metrics["timing"] = {
            "timed_rounds": TIMED_ROUNDS,
            "hot_ring_size": HOT_RING_SIZE,
            "hot_scans_per_round": HOT_SCANS_PER_ROUND,
            "probes_per_scan": PROBES_PER_SCAN,
            "probe_burst_len": PROBE_BURST_LEN,
            "base_p90_ms": round(base_p90_ms, 4),
            "cand_p90_ms": round(cand_p90_ms, 4),
            "p90_speedup": round(p90_speedup, 4),
            "base_p95_ms": round(base_p95_ms, 4),
            "cand_p95_ms": round(cand_p95_ms, 4),
            "p95_speedup": round(p95_speedup, 4),
            "base_p99_ms": round(base_p99_ms, 4),
            "cand_p99_ms": round(cand_p99_ms, 4),
            "p99_speedup": round(p99_speedup, 4),
            "base_pooled_p95_ms": round(base_pooled_p95_ms, 4),
            "cand_pooled_p95_ms": round(cand_pooled_p95_ms, 4),
            "pooled_p95_speedup": round(pooled_p95_speedup, 4),
            "base_pooled_p99_ms": round(base_pooled_p99_ms, 4),
            "cand_pooled_p99_ms": round(cand_pooled_p99_ms, 4),
            "pooled_p99_speedup": round(pooled_p99_speedup, 4),
            "p99_tail_cap_ms": round(p99_tail_cap_ms, 4),
            "base_scan_wall_sec": round(base_scan_wall_sec, 6),
            "cand_scan_wall_sec": round(cand_scan_wall_sec, 6),
            "scan_limit_sec": round(scan_limit_sec, 6),
            "scan_min_sec": round(scan_min_sec, 6),
            "max_candidate_threads": max_cand_threads,
            "cand_cooled_verify_ms": [r["cooled_verify_ms"] for r in cand_rounds],
            "base_rounds_p90_ms": [round(r["p90_ms"], 4) for r in base_rounds],
            "cand_rounds_p90_ms": [round(r["p90_ms"], 4) for r in cand_rounds],
            "base_rounds_p95_ms": [round(r["p95_ms"], 4) for r in base_rounds],
            "cand_rounds_p95_ms": [round(r["p95_ms"], 4) for r in cand_rounds],
            "base_rounds_p99_ms": [round(r["p99_ms"], 4) for r in base_rounds],
            "cand_rounds_p99_ms": [round(r["p99_ms"], 4) for r in cand_rounds],
        }

        if base_p90_ms < MIN_BASELINE_STALL_MS or base_p99_ms < MIN_BASELINE_STALL_MS:
            raise RuntimeError(
                f"baseline_stall_guard_failed: base_p90={base_p90_ms:.3f}ms "
                f"base_p99={base_p99_ms:.3f}ms < {MIN_BASELINE_STALL_MS:.1f}ms"
            )
        if cand_scan_wall_sec > scan_limit_sec:
            raise RuntimeError(
                f"scan_wall_regression: cand={cand_scan_wall_sec:.4f}s > limit={scan_limit_sec:.4f}s "
                f"(base={base_scan_wall_sec:.4f}s)"
            )
        if cand_scan_wall_sec < scan_min_sec:
            raise RuntimeError(
                f"scan_wall_implausibly_short: cand={cand_scan_wall_sec:.4f}s < min={scan_min_sec:.4f}s "
                f"(base={base_scan_wall_sec:.4f}s)"
            )
        if cand_p95_ms >= base_p95_ms or p95_speedup < MIN_P95_SPEEDUP or pooled_p95_speedup < MIN_P95_SPEEDUP:
            raise RuntimeError(
                f"p95_tail_hard_gate_failed: cand_p95={cand_p95_ms:.4f}ms base_p95={base_p95_ms:.4f}ms "
                f"p95_sp={p95_speedup:.2f}x pooled_p95_sp={pooled_p95_speedup:.2f}x < {MIN_P95_SPEEDUP:.1f}x"
            )
        if cand_p99_ms >= base_p99_ms or p99_speedup < MIN_P99_SPEEDUP or pooled_p99_speedup < MIN_P99_SPEEDUP:
            raise RuntimeError(
                f"p99_tail_regression: cand_p99={cand_p99_ms:.4f}ms base_p99={base_p99_ms:.4f}ms "
                f"p99_sp={p99_speedup:.2f}x pooled_p99_sp={pooled_p99_speedup:.2f}x < {MIN_P99_SPEEDUP:.1f}x"
            )
        if cand_p99_ms > p99_tail_cap_ms or cand_pooled_p99_ms > p99_tail_cap_ms:
            raise RuntimeError(
                f"p99_tail_spike_gate_failed: cand_p99={cand_p99_ms:.4f}ms "
                f"pooled_p99={cand_pooled_p99_ms:.4f}ms > cap={p99_tail_cap_ms:.4f}ms "
                f"(cand_p90={cand_p90_ms:.4f}ms)"
            )

        reward = _roofline_score(p90_speedup)
        metrics["status"] = "ok"
        metrics["reward"] = reward
        float_reward.write_float_reward_atomic(args.reward_txt, reward, rubric=None)
        _write_metrics(args.metrics_json, metrics)
        print(
            f"VERIFIER_RESULT reward={reward:.4f} base_p90={base_p90_ms:.3f}ms "
            f"cand_p90={cand_p90_ms:.3f}ms p90_sp={p90_speedup:.2f}x "
            f"base_p95={base_p95_ms:.3f}ms cand_p95={cand_p95_ms:.3f}ms p95_sp={p95_speedup:.2f}x "
            f"base_p99={base_p99_ms:.3f}ms cand_p99={cand_p99_ms:.3f}ms p99_sp={p99_speedup:.2f}x "
            f"scan_base={base_scan_wall_sec:.3f}s scan_cand={cand_scan_wall_sec:.3f}s "
            f"cpu_drift={probe_drift:.2%} max_threads={max_cand_threads}",
            flush=True,
        )
        return 0
    except Exception as exc:
        metrics["status"] = "failed"
        metrics["reward"] = 0.0
        metrics["failure_reason"] = str(exc)
        float_reward.write_float_reward_atomic(args.reward_txt, 0.0, rubric=None)
        _write_metrics(args.metrics_json, metrics)
        print(f"VERIFIER_FAILED: {exc}", file=sys.stderr, flush=True)
        return 0
    finally:
        _enforce_uid_clean(BASELINE_UID)
        _enforce_uid_clean(CANDIDATE_UID)
        shutil.rmtree(staging_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
