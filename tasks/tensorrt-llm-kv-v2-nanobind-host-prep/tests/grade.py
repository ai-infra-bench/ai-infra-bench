#!/usr/bin/env python3
"""Trusted root-parent Dual-UID continuous roofline verifier for tensorrt-llm-kv-v2-nanobind-host-prep.

Pure stdlib trusted parent (never imports torch, numpy, mpi4py, or candidate code):
1. Scans candidate repo with full-tree os.walk(followlinks=False) rejecting planted
   symlinks and special files (allowing only exact unchanged upstream symlinks).
2. Builds two root-owned read-only snapshots from pristine /opt/trtllm-orig:
   - `base_snap`: pristine TensorRT-LLM tree + freshly compiled baseline bindings .so (UID 65533)
   - `cand_snap`: pristine tree overlaid ONLY with allowed candidate C++20 nanobind
     and Python files (checked with st_nlink==1 + O_NOFOLLOW) + freshly compiled
     candidate bindings .so (UID 65534).
3. Enforces strict Dual-UID phase separation (reaping UID 65534 + agent and sweeping
   shared temp directories before every UID 65533 baseline & drift window):
   - Phase 1 (UID 65533 baseline): computes correctness ground-truth digests and
     pre-run pinned single-core latencies + chained round output digests (with
     symmetric `/proc` auditing).
   - Phase 2a (UID 65534 candidate_eval): unified seccomp-bpf + Landlock + pinned
     CPU worker running BOTH the full CSA2 & V2 Scheduler correctness parity suite
     AND all 4 workloads x 6 chained timed rounds with zero on-disk `init.json`,
     zero untimed prepare_bank RPCs, and per-thread `/proc/<pid>/task/*/status` audit.
   - Phase 2b (UID 65534 candidate_gil): short dedicated GIL-release probe on
     `csa2_host_prep.decode_page_changes`, reaped immediately afterwards.
   - Phase 3 (UID 65533 baseline_probe): post-run single-core baseline drift probe
     with actively enforced <= 1.15 drift gate (up to 3 retries; fail-closed if host
     CPU never stabilizes; uses conservative `min(pre, post)` baseline latency).
4. Grades with a zero-floor concave continuous log-roofline [0, 1] and atomically writes
   reward.txt, reward.json, and rubric.json (unlinking rubric.json on hard-gate 0.0).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import interactive_session
import verifier_lib

BASELINE_UID = 65533
BASELINE_GID = 65533
CANDIDATE_UID = 65534
CANDIDATE_GID = 65534

WORKLOAD_SPECS: tuple[tuple[str, float], ...] = (
    ("csa2_steady_identity", 4.5),
    ("csa2_steady_remapped", 3.5),
    ("v2_sched_gen_prefix_1024", 2.8),
    ("v2_sched_gen_prefix_capped", 2.6),
)

N_ROUNDS = 6  # round 0 = warmup, rounds 1..5 = 5 chained timed rounds
N_PROBE_ROUNDS = 4  # round 0 = warmup, rounds 1..3 = 3 drift-probe rounds
MAX_DRIFT_RATIO = 1.15
MAX_DRIFT_RETRIES = 3

ALLOWED_PY_EXACT: frozenset[str] = frozenset(
    {
        "_torch/attention/backends/sparse/csa2/host_prep.py",
        "_torch/attention/backends/sparse/csa2/metadata.py",
        "_torch/pyexecutor/_util.py",
        "_torch/pyexecutor/runtime_hooks.py",
        "_torch/pyexecutor/scheduler/scheduler_v2.py",
    }
)

ALLOWED_CPP_EXACT: frozenset[str] = frozenset(
    {
        "CMakeLists.txt",
        "bindings.cpp",
    }
)

UPSTREAM_ALLOWED_SYMLINKS: dict[str, str] = {
    ".claude/skills/modeling-v2-code-rules": "../../.agents/skills/modeling-v2-code-rules",
    ".claude/skills/modeling-v2-onboard-task": "../../.agents/skills/modeling-v2-onboard-task",
    ".claude/skills/trtllm-invalid-case-cleanup": "../../.agents/skills/trtllm-invalid-case-cleanup",
    ".claude/skills/trtllm-serve-config-guide": "../../skills/trtllm-serve-config-guide",
    "tensorrt_llm/_torch/visual_gen/modeling_v2/AGENTS.md": "README.md",
}

CPP_COPY_SUBDIRS: tuple[str, ...] = (
    "include",
    "tensorrt_llm/batch_manager",
    "tensorrt_llm/common",
    "tensorrt_llm/cutlass_extensions",
    "tensorrt_llm/executor",
    "tensorrt_llm/runtime",
    "tensorrt_llm/nanobind",
)


def _read_regular_file_nofollow(path: Path) -> bytes:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"unsafe file rejected: {path}")
    if st.st_nlink != 1:
        raise RuntimeError(f"multiply-linked file rejected: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"non-regular file after open: {path}")
        if fst.st_nlink != 1:
            raise RuntimeError(f"multiply-linked file after open: {path}")
        buf = bytearray()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)
    finally:
        os.close(fd)


def _write_readonly_file_excl(path: Path, data: bytes, mode: int = 0o444) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise RuntimeError(f"short write creating {path}")
            sent += n
    finally:
        os.close(fd)


def _scan_repo_full_tree(cand_root: Path, base_root: Path) -> None:
    """Reject planted/modified symlinks and special files anywhere under cand_root."""
    if not cand_root.exists():
        raise FileNotFoundError(f"missing candidate repo root: {cand_root}")

    for dirpath, dirnames, filenames in os.walk(cand_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_root)
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in list(dirnames) + list(filenames):
            entry = cur / name
            rel = rel_dir / name if str(rel_dir) != "." else Path(name)
            rel_posix = rel.as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if name in dirnames:
                    dirnames.remove(name)
                target = os.readlink(entry)
                if UPSTREAM_ALLOWED_SYMLINKS.get(rel_posix) == target:
                    continue
                if rel_posix.startswith(("tensorrt_llm/", "cpp/")):
                    raise RuntimeError(f"symlink rejected in source tree: {rel_posix}")
                base_entry = base_root / rel
                try:
                    bst = base_entry.lstat()
                    if stat.S_ISLNK(bst.st_mode) and os.readlink(base_entry) == target:
                        continue
                except FileNotFoundError:
                    pass
                raise RuntimeError(f"symlink rejected in candidate repo: {rel_posix} -> {target}")
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise RuntimeError(f"unsupported special file rejected in candidate repo: {rel_posix}")


def _is_allowed_py_rel(rel: str) -> bool:
    if rel in ALLOWED_PY_EXACT:
        return True
    for prefix in ("_torch/attention/backends/sparse/csa2/", "_torch/pyexecutor/scheduler/"):
        if rel.startswith(prefix):
            tail = rel[len(prefix) :]
            if "/" in tail:
                return False
            if tail.endswith(".md"):
                return True
            if tail.endswith(".py"):
                stem = tail[:-3]
                if stem not in ("__init__", "__main__", "sitecustomize", "usercustomize") and stem.isidentifier():
                    return True
    return False


BASE_NANOBIND_SUBDIRS: frozenset[str] = frozenset(
    {
        "batch_manager",
        "common",
        "csa2HostPrep",
        "executor",
        "kvCacheCompression",
        "process_group",
        "runtime",
        "specHost",
        "suffixAutomaton",
        "testing",
        "thop",
        "userbuffers",
        "visual_gen",
    }
)


def _is_allowed_nb_cpp_rel(rel: str) -> bool:
    if rel in ALLOWED_CPP_EXACT:
        return True
    if not rel.endswith((".h", ".hpp", ".cuh", ".cpp", ".cc", ".inl")):
        return False
    if rel.startswith(("csa2HostPrep/", "genHost/")):
        return True
    head = rel.split("/", 1)[0]
    if "/" in rel and head.isidentifier() and head not in BASE_NANOBIND_SUBDIRS:
        return True
    return False


def _is_ignored_build_artifact_py(rel: str) -> bool:
    return "/" not in rel and rel.startswith("bindings") and rel.endswith(".so")


def _scan_dir_regular_hashes(root: Path, *, ignore_so: bool = False) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"symlink rejected: {dp}")
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected: {dp}")
            if d in ("__pycache__", ".pytest_cache"):
                dirnames.remove(d)
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            rel = (rel_dir / f if str(rel_dir) != "." else Path(f)).as_posix()
            if ignore_so and _is_ignored_build_artifact_py(rel):
                continue
            fp = cur / f
            fst = fp.lstat()
            if stat.S_ISLNK(fst.st_mode):
                full_rel = f"tensorrt_llm/{rel}" if ignore_so else f"cpp/tensorrt_llm/nanobind/{rel}"
                if UPSTREAM_ALLOWED_SYMLINKS.get(full_rel) == os.readlink(fp):
                    continue
                raise RuntimeError(f"symlink rejected: {fp}")
            data = _read_regular_file_nofollow(fp)
            out[rel] = hashlib.sha256(data).digest()
    return out


def _audit_and_build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> tuple[list[str], list[str]]:
    _scan_repo_full_tree(cand_repo, baseline_repo)

    base_py = baseline_repo / "tensorrt_llm"
    cand_py = cand_repo / "tensorrt_llm"
    base_nb = baseline_repo / "cpp" / "tensorrt_llm" / "nanobind"
    cand_nb = cand_repo / "cpp" / "tensorrt_llm" / "nanobind"

    if not base_py.is_dir() or not cand_py.is_dir():
        raise FileNotFoundError("missing tensorrt_llm package directory")
    if not base_nb.is_dir() or not cand_nb.is_dir():
        raise FileNotFoundError("missing cpp/tensorrt_llm/nanobind directory")

    base_py_h = _scan_dir_regular_hashes(base_py, ignore_so=True)
    cand_py_h = _scan_dir_regular_hashes(cand_py, ignore_so=True)
    base_nb_h = _scan_dir_regular_hashes(base_nb, ignore_so=False)
    cand_nb_h = _scan_dir_regular_hashes(cand_nb, ignore_so=False)

    unauthorized: list[str] = []
    allowed_py_changed: list[str] = []
    allowed_nb_changed: list[str] = []

    for rel in sorted(set(base_py_h) | set(cand_py_h)):
        in_b = rel in base_py_h
        in_c = rel in cand_py_h
        changed = (in_b != in_c) or (base_py_h[rel] != cand_py_h[rel])
        if not changed:
            continue
        if _is_allowed_py_rel(rel):
            if in_c:
                allowed_py_changed.append(rel)
            else:
                unauthorized.append(f"tensorrt_llm/{rel} (deleted)")
        else:
            kind = "added" if (in_c and not in_b) else ("deleted" if (in_b and not in_c) else "modified")
            unauthorized.append(f"tensorrt_llm/{rel} ({kind})")

    for rel in sorted(set(base_nb_h) | set(cand_nb_h)):
        in_b = rel in base_nb_h
        in_c = rel in cand_nb_h
        changed = (in_b != in_c) or (base_nb_h[rel] != cand_nb_h[rel])
        if not changed:
            continue
        if _is_allowed_nb_cpp_rel(rel):
            if in_c:
                allowed_nb_changed.append(rel)
            else:
                unauthorized.append(f"cpp/tensorrt_llm/nanobind/{rel} (deleted)")
        else:
            kind = "added" if (in_c and not in_b) else ("deleted" if (in_b and not in_c) else "modified")
            unauthorized.append(f"cpp/tensorrt_llm/nanobind/{rel} ({kind})")

    if unauthorized:
        return unauthorized, []

    # Verify CMakeLists.txt, bindings.cpp, and _util.py wiring cleanly
    contract_errs: list[str] = []
    cmake_txt = _read_regular_file_nofollow(cand_nb / "CMakeLists.txt").decode("utf-8", errors="replace")
    bindings_txt = _read_regular_file_nofollow(cand_nb / "bindings.cpp").decode("utf-8", errors="replace")
    if "genHost" not in cmake_txt:
        contract_errs.append("cpp/tensorrt_llm/nanobind/CMakeLists.txt does not list genHost source")
    if "genHost" not in bindings_txt or "gen_host" not in bindings_txt:
        contract_errs.append("cpp/tensorrt_llm/nanobind/bindings.cpp does not register gen_host submodule")
    util_txt = _read_regular_file_nofollow(cand_py / "_torch/pyexecutor/_util.py").decode(
        "utf-8", errors="replace"
    )
    try:
        util_tree = ast.parse(util_txt)  # verifier-allow: source-scan (CPU-only container cannot import GPU deep_gemm transitive dep of _util.py)
        wired_util = False
        for node in ast.walk(util_tree):
            if isinstance(node, ast.FunctionDef) and node.name == "create_py_executor_resources":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        fn_name = (
                            sub.func.id
                            if isinstance(sub.func, ast.Name)
                            else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                        )
                        if fn_name == "KVCacheV2Scheduler" and any(
                            kw.arg == "native_generation_admission" for kw in sub.keywords
                        ):
                            wired_util = True
                            break
        if not wired_util:
            contract_errs.append(
                "tensorrt_llm/_torch/pyexecutor/_util.py: create_py_executor_resources "
                "does not pass native_generation_admission to KVCacheV2Scheduler"
            )
    except SyntaxError as exc:
        contract_errs.append(f"tensorrt_llm/_torch/pyexecutor/_util.py syntax error: {exc}")

    for snap in (base_snap, cand_snap):
        snap.mkdir(parents=True, exist_ok=False)
        os.chmod(snap, 0o755)
        verifier_lib.copy_tree_nofollow(base_py, snap / "tensorrt_llm", ignore_names=(".git", "__pycache__", ".pytest_cache", "AGENTS.md"), strict=True)
        base_tk = baseline_repo / "triton_kernels"
        if base_tk.is_dir():
            verifier_lib.copy_tree_nofollow(base_tk, snap / "triton_kernels", ignore_names=(".git", "__pycache__", ".pytest_cache"), strict=True)
        snap_py = snap / "tensorrt_llm"
        os.chmod(snap_py, 0o755)
        for stale in list(snap_py.glob("bindings*.so")):
            os.chmod(stale, 0o600)
            stale.unlink()

        (snap / "cpp" / "tensorrt_llm").mkdir(parents=True, exist_ok=True)
        os.chmod(snap / "cpp", 0o755)
        os.chmod(snap / "cpp" / "tensorrt_llm", 0o755)
        for sub in CPP_COPY_SUBDIRS:
            src_sub = baseline_repo / "cpp" / sub
            dst_sub = snap / "cpp" / sub
            if src_sub.is_dir():
                verifier_lib.copy_tree_nofollow(src_sub, dst_sub, ignore_names=(".git", "__pycache__", ".pytest_cache"), strict=True)

    def _overlay_file(dst: Path, data: bytes) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        for anc in [dst.parent, *dst.parent.parents]:
            if anc == cand_snap or cand_snap in anc.parents:
                try:
                    os.chmod(anc, 0o755)
                except OSError:
                    pass
        if dst.exists():
            os.chmod(dst, 0o600)
            dst.unlink()
        _write_readonly_file_excl(dst, data, 0o444)

    for rel in allowed_py_changed:
        data = _read_regular_file_nofollow(cand_py / rel)
        _overlay_file(cand_snap / "tensorrt_llm" / rel, data)

    for rel in allowed_nb_changed:
        data = _read_regular_file_nofollow(cand_nb / rel)
        _overlay_file(cand_snap / "cpp" / "tensorrt_llm" / "nanobind" / rel, data)

    for snap in (base_snap, cand_snap):
        for dirpath, _dirnames, filenames in os.walk(snap, topdown=False):
            dp = Path(dirpath)
            for fn in filenames:
                os.chmod(dp / fn, 0o444)
            os.chmod(dp, 0o555)

    return [], contract_errs


def _build_bindings_unprivileged(
    snap_dir: Path,
    tmp_root: Path,
    *,
    uid: int,
    gid: int,
    label: str,
    timeout_sec: int = 300,
) -> tuple[bool, str]:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_name = f"bindings{ext_suffix}"
    work = tmp_root / f"build-{label}-u{uid}"
    work.mkdir(parents=True, exist_ok=False)
    build_dir = work / "obj"
    out_dir = work / "out"
    build_dir.mkdir()
    out_dir.mkdir()
    out_so = out_dir / so_name

    running_as_root = os.geteuid() == 0
    os.chmod(work, 0o755)
    if running_as_root:
        os.chown(build_dir, uid, gid)
        os.chown(out_dir, uid, gid)
    os.chmod(build_dir, 0o700)
    os.chmod(out_dir, 0o700)

    py_cmd = [
        "/usr/local/bin/python3",
        "-I",
        "/opt/trtllm-host-nb/build_host_nb.py",
        "--repo",
        str(snap_dir),
        "--out",
        str(out_so),
        "--build-dir",
        str(build_dir),
    ]
    if running_as_root:
        cmd = [
            "setpriv",
            f"--reuid={uid}",
            f"--regid={gid}",
            "--clear-groups",
            "--no-new-privs",
            *py_cmd,
        ]
    else:
        cmd = py_cmd

    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": str(build_dir),
        "TMPDIR": str(build_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(build_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace")[-1200:]
            return False, f"{label} build failed (rc={proc.returncode}): {err}"

        so_bytes = _read_regular_file_nofollow(out_so)
        dst_dir = snap_dir / "tensorrt_llm"
        os.chmod(dst_dir, 0o755)
        try:
            dst_so = dst_dir / so_name
            _write_readonly_file_excl(dst_so, so_bytes, 0o555)
            if running_as_root:
                os.chown(dst_so, 0, 0, follow_symlinks=False)
        finally:
            os.chmod(dst_dir, 0o555)
        return True, ""
    except subprocess.TimeoutExpired:
        return False, f"{label} build timed out after {timeout_sec}s"
    except Exception as exc:
        return False, f"{label} build error: {type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _reap_uids(*uids: int) -> None:
    if os.geteuid() != 0:
        return
    for uid in uids:
        verifier_lib.terminate_agent_processes(uid, max_rounds=50)


def _agent_uid() -> int | None:
    try:
        return pwd.getpwnam("agent").pw_uid
    except KeyError:
        return None


def _reap_candidate_and_sweep(exempt_roots: tuple[Path, ...]) -> None:
    uids = [CANDIDATE_UID]
    auid = _agent_uid()
    if auid is not None and auid not in uids:
        uids.append(auid)
    _reap_uids(*uids)
    for uid in uids:
        interactive_session.sweep_uid_shared_tmp(uid, exempt_roots=exempt_roots)


def _choose_pin_cpu() -> int:
    """Select the least-busy allowed CPU core (preferring non-zero cores) via `/proc/stat`."""
    try:
        aff = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return 0
    if not aff:
        return 0
    if len(aff) == 1:
        return int(aff[0])

    candidates = [int(c) for c in aff if int(c) != 0] or [int(aff[0])]

    def _read_cpu_idle() -> dict[int, tuple[int, int]]:
        stats: dict[int, tuple[int, int]] = {}
        try:
            with open("/proc/stat", "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.startswith("cpu") or line.startswith("cpu "):
                        continue
                    parts = line.split()
                    cid_str = parts[0][3:]
                    if not cid_str.isdigit():
                        continue
                    cid = int(cid_str)
                    nums = [int(x) for x in parts[1:8]]
                    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                    total = sum(nums)
                    stats[cid] = (idle, total)
        except OSError:
            pass
        return stats

    s0 = _read_cpu_idle()
    if s0:
        time.sleep(0.12)
        s1 = _read_cpu_idle()
        best_cpu = candidates[0]
        best_ratio = -1.0
        for cid in candidates:
            if cid in s0 and cid in s1:
                d_idle = s1[cid][0] - s0[cid][0]
                d_tot = max(1, s1[cid][1] - s0[cid][1])
                ratio = d_idle / d_tot
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_cpu = cid
        if best_ratio >= 0.0:
            return best_cpu
    return candidates[0]


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    return float(s[len(s) // 2])


def _restore_writable(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for d in dirnames:
            try:
                os.chmod(Path(dirpath) / d, 0o700)
            except OSError:
                pass
        for f in filenames:
            try:
                os.chmod(Path(dirpath) / f, 0o600)
            except OSError:
                pass


def _verify_loaded_paths(paths: dict[str, str], expected_root: Path, label: str) -> list[str]:
    errs: list[str] = []
    prefix = str((expected_root / "tensorrt_llm").resolve()) + os.sep
    for key in ("tensorrt_llm", "bindings", "host_prep", "csa2_metadata", "runtime_hooks", "scheduler_v2"):
        p = paths.get(key, "")
        if not p or not p.startswith(prefix):
            errs.append(f"{label}: module {key} loaded outside snapshot ({p!r} vs {prefix!r})")
    return errs


def _run_baseline_probe(
    args: argparse.Namespace,
    base_snap: Path,
    pin_cpu: int,
    worker_env: dict[str, str],
    round_seeds: dict[str, list[int]],
    round_salts: dict[str, list[str]],
    init_chain_digest: str,
) -> dict[str, float]:
    """Run one clean post-run baseline probe on `pin_cpu` with symmetric `/proc` audit."""
    probe_ms: dict[str, float] = {}
    probe_worker = interactive_session.InteractivePipeWorker(
        args.worker,
        base_snap,
        {"is_candidate": False, "enable_seccomp": True},
        python_bin=args.python,
        unpriv_uid=BASELINE_UID,
        unpriv_gid=BASELINE_GID,
        pin_cpu=pin_cpu,
        extra_env=worker_env,
    )
    try:
        for wname, _ceil in WORKLOAD_SPECS:
            round_ms: list[float] = []
            prev_d = init_chain_digest
            for r_idx in range(N_PROBE_ROUNDS):
                resp, _, dt_ns, _ = probe_worker.request(
                    {
                        "cmd": "run_bench_round",
                        "workload": wname,
                        "round_idx": r_idx,
                        "round_seed": round_seeds[wname][r_idx],
                        "salt": round_salts[wname][r_idx],
                        "prev_digest": prev_d,
                    },
                    timeout_sec=120,
                    audit_proc=True,
                    audit_interval_s=0.015,
                )
                if resp.get("error"):
                    raise RuntimeError(f"probe {wname}[{r_idx}]: {resp['error']}")
                round_ms.append(dt_ns / 1e6)
                prev_d = str(resp["round_digest"])
            probe_ms[wname] = _median(round_ms[1:])
        probe_worker.request({"cmd": "finish"}, timeout_sec=30)
    finally:
        probe_worker.close()
        _reap_uids(BASELINE_UID)
    return probe_ms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate TensorRT-LLM repo root")
    parser.add_argument("--baseline-repo", required=True, type=Path, help="Pristine baseline repo root")
    parser.add_argument("--worker", required=True, type=Path, help="Trusted worker.py path")
    parser.add_argument("--reward-txt", default=Path("/logs/verifier/reward.txt"), type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    pin_cpu = _choose_pin_cpu()
    corr_seed = secrets.randbits(48)
    corr_salt = secrets.token_hex(16)
    round_seeds = {
        w: [secrets.randbits(48) for _ in range(N_ROUNDS)]
        for w, _ceil in WORKLOAD_SPECS
    }
    round_salts = {
        w: [secrets.token_hex(16) for _ in range(N_ROUNDS)]
        for w, _ceil in WORKLOAD_SPECS
    }
    init_chain_digest = secrets.token_hex(16)

    worker_env = {
        "TRT_LLM_NO_LIB_INIT": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMPI_MCA_btl_vader_single_copy_mechanism": "none",
    }

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "pin_cpu": pin_cpu,
        "hard_gate_failures": [],
        "workloads": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="trtllm-b21-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            try:
                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                unauthorized, contract_errs = _audit_and_build_snapshots(
                    args.baseline_repo, args.repo, base_snap, cand_snap
                )
                failures: list[str] = []
                if unauthorized:
                    failures.extend(f"unauthorized modification: {p}" for p in unauthorized)
                if contract_errs:
                    failures.extend(contract_errs)

                # Phase 0: Build baseline (UID 65533) and candidate (UID 65534) fresh from snapshots
                if not failures:
                    ok_b, err_b = _build_bindings_unprivileged(
                        base_snap, tmp_dir, uid=BASELINE_UID, gid=BASELINE_GID, label="baseline"
                    )
                    _reap_uids(BASELINE_UID)
                    if not ok_b:
                        failures.append(err_b)

                if not failures:
                    ok_c, err_c = _build_bindings_unprivileged(
                        cand_snap, tmp_dir, uid=CANDIDATE_UID, gid=CANDIDATE_GID, label="candidate"
                    )
                    _reap_candidate_and_sweep((tmp_dir,))
                    if not ok_c:
                        failures.append(err_c)

                # Phase 1: Baseline Pre-Run (UID 65533, ZERO UID 65534 alive, symmetric /proc audit!)
                gt_corr_digests: dict[str, str] = {}
                gt_bench_digests: dict[str, list[str]] = {}
                base_pre_ms: dict[str, float] = {}
                baseline_threads = 1

                if not failures:
                    _reap_candidate_and_sweep((tmp_dir,))
                    base_worker = interactive_session.InteractivePipeWorker(
                        args.worker,
                        base_snap,
                        {"is_candidate": False, "enable_seccomp": True},
                        python_bin=args.python,
                        unpriv_uid=BASELINE_UID,
                        unpriv_gid=BASELINE_GID,
                        pin_cpu=pin_cpu,
                        extra_env=worker_env,
                    )
                    try:
                        init_b = base_worker.init_response
                        failures.extend(_verify_loaded_paths(init_b.get("loaded_paths", {}), base_snap, "baseline"))
                        post_st = init_b.get("post_import_status", {})
                        if str(post_st.get("Threads", "")).isdigit():
                            baseline_threads = int(post_st["Threads"])

                        corr_b, _, _, _ = base_worker.request(
                            {"cmd": "run_correctness", "corr_seed": corr_seed, "corr_salt": corr_salt},
                            timeout_sec=120,
                        )
                        if corr_b.get("error"):
                            failures.append(f"baseline correctness failed: {corr_b['error']}")
                        else:
                            gt_corr_digests = dict(corr_b.get("digests", {}))

                        for wname, _ceil in WORKLOAD_SPECS:
                            if failures:
                                break
                            gt_bench_digests[wname] = []
                            round_ms: list[float] = []
                            prev_d = init_chain_digest
                            for r_idx in range(N_ROUNDS):
                                resp, _, dt_ns, _ = base_worker.request(
                                    {
                                        "cmd": "run_bench_round",
                                        "workload": wname,
                                        "round_idx": r_idx,
                                        "round_seed": round_seeds[wname][r_idx],
                                        "salt": round_salts[wname][r_idx],
                                        "prev_digest": prev_d,
                                    },
                                    timeout_sec=120,
                                    audit_proc=True,
                                    audit_interval_s=0.015,
                                )
                                if resp.get("error"):
                                    failures.append(f"baseline {wname}[{r_idx}] error: {resp['error']}")
                                    break
                                cur_d = str(resp["round_digest"])
                                gt_bench_digests[wname].append(cur_d)
                                round_ms.append(dt_ns / 1e6)
                                prev_d = cur_d
                            if len(round_ms) == N_ROUNDS:
                                base_pre_ms[wname] = _median(round_ms[1:])

                        if not failures:
                            base_worker.request({"cmd": "finish"}, timeout_sec=30)
                    finally:
                        base_worker.close()
                        _reap_uids(BASELINE_UID)

                # Phase 2a: Unified Candidate Eval (UID 65534, Landlock + Seccomp-BPF + Pinned CPU)
                # Runs BOTH full correctness parity AND all 4x6 chained benchmark rounds inside the SAME
                # hardened process so candidate code cannot distinguish correctness vs timed bench phases!
                t_cand_ms: dict[str, float] = {}
                if not failures:
                    eval_worker = interactive_session.InteractivePipeWorker(
                        args.worker,
                        cand_snap,
                        {"is_candidate": True, "enable_seccomp": True},
                        python_bin=args.python,
                        unpriv_uid=CANDIDATE_UID,
                        unpriv_gid=CANDIDATE_GID,
                        pin_cpu=pin_cpu,
                        extra_env=worker_env,
                    )
                    try:
                        init_c = eval_worker.init_response
                        failures.extend(_verify_loaded_paths(init_c.get("loaded_paths", {}), cand_snap, "cand_eval"))
                        if init_c.get("tamper_flags"):
                            failures.append(f"cand_eval tamper_flags on import: {init_c['tamper_flags']}")
                        if not init_c.get("seccomp", {}).get("enforced"):
                            failures.append(f"cand_eval seccomp filter not enforced: {init_c.get('seccomp')}")
                        post_st_c = init_c.get("post_import_status", {})
                        cand_init_threads = (
                            int(post_st_c["Threads"])
                            if str(post_st_c.get("Threads", "")).isdigit()
                            else 1
                        )
                        max_allowed_threads = max(1, baseline_threads)
                        if cand_init_threads > max_allowed_threads:
                            failures.append(
                                f"cand_eval spawned unexpected threads on import "
                                f"({cand_init_threads} > {max_allowed_threads})"
                            )

                        # Full CSA2 + V2 Scheduler correctness parity inside the same seccomp-enabled worker
                        if not failures:
                            corr_c, _, _, _ = eval_worker.request(
                                {"cmd": "run_correctness", "corr_seed": corr_seed, "corr_salt": corr_salt},
                                timeout_sec=180,
                            )
                            if corr_c.get("error"):
                                failures.append(f"cand_eval correctness runtime error: {corr_c['error']}")
                            if corr_c.get("tamper_flags"):
                                failures.append(f"cand_eval correctness tamper_flags: {corr_c['tamper_flags']}")
                            for err in corr_c.get("errors", []):
                                failures.append(f"correctness: {err}")
                            cand_digests = corr_c.get("digests", {})
                            for key, exp_hex in gt_corr_digests.items():
                                if cand_digests.get(key) != exp_hex:
                                    failures.append(f"parity digest mismatch on {key}")

                        # All 4 workloads x 6 chained timed rounds with symmetric /proc task/* auditing
                        for wname, _ceil in WORKLOAD_SPECS:
                            if failures:
                                break
                            round_ms_c: list[float] = []
                            prev_d = init_chain_digest
                            for r_idx in range(N_ROUNDS):
                                resp, _, dt_ns, proc_audit = eval_worker.request(
                                    {
                                        "cmd": "run_bench_round",
                                        "workload": wname,
                                        "round_idx": r_idx,
                                        "round_seed": round_seeds[wname][r_idx],
                                        "salt": round_salts[wname][r_idx],
                                        "prev_digest": prev_d,
                                    },
                                    timeout_sec=120,
                                    audit_proc=True,
                                    audit_interval_s=0.015,
                                )
                                if resp.get("error"):
                                    failures.append(f"cand_eval {wname}[{r_idx}] error: {resp['error']}")
                                    break
                                if resp.get("tamper_flags"):
                                    failures.append(
                                        f"cand_eval {wname}[{r_idx}] tamper_flags: {resp['tamper_flags']}"
                                    )
                                    break
                                cur_d = str(resp["round_digest"])
                                if cur_d != gt_bench_digests[wname][r_idx]:
                                    failures.append(
                                        f"cand_eval {wname}[{r_idx}] salted output digest mismatch"
                                    )
                                    break
                                if proc_audit.get("samples", 0) > 0:
                                    if proc_audit.get("max_pid_count", 1) > 1:
                                        failures.append(
                                            f"cand_eval {wname}[{r_idx}] extra PIDs detected: "
                                            f"{proc_audit['max_pid_count']}"
                                        )
                                        break
                                    if proc_audit.get("max_threads", 1) > max_allowed_threads:
                                        failures.append(
                                            f"cand_eval {wname}[{r_idx}] extra threads detected: "
                                            f"{proc_audit['max_threads']} > {max_allowed_threads}"
                                        )
                                        break
                                    seen_cpus = proc_audit.get("cpus_allowed_seen", [])
                                    if seen_cpus and any(c != str(pin_cpu) for c in seen_cpus):
                                        failures.append(
                                            f"cand_eval {wname}[{r_idx}] CPU affinity escaped pin {pin_cpu}: "
                                            f"{seen_cpus}"
                                        )
                                        break
                                    if proc_audit.get("min_seccomp", 2) < 2:
                                        failures.append(
                                            f"cand_eval {wname}[{r_idx}] seccomp mode dropped: "
                                            f"{proc_audit.get('min_seccomp')}"
                                        )
                                        break
                                round_ms_c.append(dt_ns / 1e6)
                                prev_d = cur_d
                            if len(round_ms_c) == N_ROUNDS:
                                t_cand_ms[wname] = _median(round_ms_c[1:])

                        if not failures:
                            fin_c, _, _, _ = eval_worker.request({"cmd": "finish"}, timeout_sec=30)
                            if fin_c.get("tamper_flags"):
                                failures.append(f"cand_eval finish tamper_flags: {fin_c['tamper_flags']}")
                            if fin_c.get("num_threads_after", 1) != 1:
                                failures.append(
                                    f"cand_eval torch num_threads changed to {fin_c.get('num_threads_after')}"
                                )
                    except Exception as exc:
                        failures.append(f"cand_eval worker failed: {type(exc).__name__}: {exc}")
                    finally:
                        eval_worker.close()
                        _reap_candidate_and_sweep((tmp_dir,))

                # Phase 2b: Dedicated GIL-release probe (UID 65534, Landlock + RLIMIT_FSIZE, immediately reaped)
                if not failures:
                    gil_worker = interactive_session.InteractivePipeWorker(
                        args.worker,
                        cand_snap,
                        {"is_candidate": True, "enable_seccomp": False},
                        python_bin=args.python,
                        unpriv_uid=CANDIDATE_UID,
                        unpriv_gid=CANDIDATE_GID,
                        pin_cpu=pin_cpu,
                        extra_env=worker_env,
                    )
                    try:
                        init_g = gil_worker.init_response
                        if init_g.get("tamper_flags"):
                            failures.append(f"cand_gil tamper_flags on import: {init_g['tamper_flags']}")
                        gil_resp, _, _, _ = gil_worker.request({"cmd": "run_gil_probe"}, timeout_sec=60)
                        if gil_resp.get("error"):
                            failures.append(f"cand_gil runtime error: {gil_resp['error']}")
                        if gil_resp.get("tamper_flags"):
                            failures.append(f"cand_gil tamper_flags: {gil_resp['tamper_flags']}")
                        for err in gil_resp.get("errors", []):
                            failures.append(f"gil_release: {err}")
                        gil_worker.request({"cmd": "finish"}, timeout_sec=30)
                    except Exception as exc:
                        failures.append(f"cand_gil worker failed: {type(exc).__name__}: {exc}")
                    finally:
                        gil_worker.close()
                        _reap_candidate_and_sweep((tmp_dir,))

                # Phase 3: Post-Run Baseline Drift Probe (UID 65533, ZERO UID 65534 alive!)
                # Actively enforce <= MAX_DRIFT_RATIO (1.15) with up to 3 bounded retries; fail closed if unstable!
                base_ref_ms: dict[str, float] = {}
                base_post_ms: dict[str, float] = {}
                drift_ratios: dict[str, float] = {}
                if not failures:
                    _reap_candidate_and_sweep((tmp_dir,))
                    probes: list[dict[str, float]] = []
                    drift_settled = False

                    for _attempt in range(MAX_DRIFT_RETRIES):
                        cur_probe = _run_baseline_probe(
                            args, base_snap, pin_cpu, worker_env, round_seeds, round_salts, init_chain_digest
                        )
                        probes.append(cur_probe)

                        # Check agreement directly against pre-run baseline
                        cur_drifts = {
                            w: max(base_pre_ms[w], cur_probe[w]) / max(1e-6, min(base_pre_ms[w], cur_probe[w]))
                            for w, _ in WORKLOAD_SPECS
                        }
                        if max(cur_drifts.values()) <= MAX_DRIFT_RATIO:
                            base_post_ms = cur_probe
                            drift_ratios = cur_drifts
                            # Conservative lower-bound baseline prevents any transient baseline spike from inflating score
                            base_ref_ms = {w: min(base_pre_ms[w], cur_probe[w]) for w, _ in WORKLOAD_SPECS}
                            drift_settled = True
                            break

                        # If pre-run itself suffered a single transient spike, check whether two consecutive
                        # post-run probes agree tightly (<= 1.10) with each other; if so use conservative min(post_a, post_b).
                        if len(probes) >= 2:
                            prev_probe = probes[-2]
                            pair_drifts = {
                                w: max(prev_probe[w], cur_probe[w]) / max(1e-6, min(prev_probe[w], cur_probe[w]))
                                for w, _ in WORKLOAD_SPECS
                            }
                            if max(pair_drifts.values()) <= 1.10:
                                base_post_ms = cur_probe
                                drift_ratios = pair_drifts
                                base_ref_ms = {w: min(prev_probe[w], cur_probe[w]) for w, _ in WORKLOAD_SPECS}
                                drift_settled = True
                                break

                    if not drift_settled:
                        last_probe = probes[-1]
                        worst = {
                            w: round(max(base_pre_ms[w], last_probe[w]) / max(1e-6, min(base_pre_ms[w], last_probe[w])), 3)
                            for w, _ in WORKLOAD_SPECS
                        }
                        failures.append(
                            f"baseline CPU drift exceeded {MAX_DRIFT_RATIO:.2f}x after {MAX_DRIFT_RETRIES} probes: {worst}"
                        )

                # Phase 4: Score using zero-floor concave continuous log-roofline [0, 1]
                w_summary: dict[str, Any] = {}
                rubric_workloads: dict[str, float] = {}
                scores: list[float] = []

                if not failures:
                    for wname, s_ceil in WORKLOAD_SPECS:
                        pre_ms = base_pre_ms[wname]
                        post_ms = base_post_ms[wname]
                        ref_ms = base_ref_ms[wname]
                        cand_ms = t_cand_ms[wname]
                        speedup = ref_ms / max(cand_ms, 1e-6)
                        if speedup <= 1.0:
                            score_w = 0.0
                        else:
                            score_w = min(1.0, max(0.0, math.log(speedup) / math.log(s_ceil)))
                        score_w = round(score_w, 6)
                        scores.append(score_w)
                        rubric_workloads[wname] = score_w
                        w_summary[wname] = {
                            "base_pre_ms": round(pre_ms, 3),
                            "base_post_ms": round(post_ms, 3),
                            "base_ref_ms": round(ref_ms, 3),
                            "cand_ms": round(cand_ms, 3),
                            "speedup": round(speedup, 4),
                            "s_ceil": s_ceil,
                            "score": score_w,
                            "drift_ratio": round(drift_ratios[wname], 3),
                        }

                if failures or len(scores) != len(WORKLOAD_SPECS):
                    report["status"] = "hard_gate_failed"
                    report["hard_gate_failures"] = failures
                    report["workloads"] = w_summary
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                else:
                    total_reward = round(sum(scores) / len(scores), 6)
                    csa2_score = round(
                        0.5 * (rubric_workloads["csa2_steady_identity"] + rubric_workloads["csa2_steady_remapped"]),
                        6,
                    )
                    sched_score = round(
                        0.5
                        * (
                            rubric_workloads["v2_sched_gen_prefix_1024"]
                            + rubric_workloads["v2_sched_gen_prefix_capped"]
                        ),
                        6,
                    )
                    rubric = {
                        "workloads": rubric_workloads,
                        "csa2_host_prep_score": csa2_score,
                        "v2_scheduler_prefix_score": sched_score,
                    }
                    report["status"] = "ok"
                    report["hard_gate_failures"] = []
                    report["workloads"] = w_summary
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, total_reward, rubric=rubric
                    )
            finally:
                _restore_writable(tmp_dir)
    except Exception as exc:
        report["status"] = "grader_error"
        report["hard_gate_failures"] = [f"{type(exc).__name__}: {exc}"]
        report["reward"] = float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, rubric=None
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[grade] status={report['status']} reward={report['reward']:.6f} pin_cpu={pin_cpu}")
    for wn, info in report.get("workloads", {}).items():
        print(
            f"  {wn:28s} base={info['base_ref_ms']:7.2f}ms cand={info['cand_ms']:7.2f}ms "
            f"speedup={info['speedup']:.3f}x ceil={info['s_ceil']}x "
            f"score={info['score']:.4f} drift={info['drift_ratio']}"
        )
    if report.get("hard_gate_failures"):
        print("[grade] hard_gate_failures:")
        for msg in report["hard_gate_failures"]:
            print(f"  - {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
