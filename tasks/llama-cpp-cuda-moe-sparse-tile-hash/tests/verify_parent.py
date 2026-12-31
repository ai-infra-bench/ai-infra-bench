#!/usr/bin/env python3
"""Trusted root parent verifier for ai-infra-bench/llama-cpp-cuda-moe-sparse-tile-hash.

Implements hardened continuous roofline verification:
- Convergent agent/worker process reaping (verifier_lib.terminate_agent_processes) with
  explicit UID-65534 zero-process assertions before base timing and hardware probes.
- Strict O_NOFOLLOW root-owned read-only snapshot of candidate `ggml/src/ggml-cuda/`
  plus top-level symlink/FIFO audit over `/workspace/llama.cpp` (copy_tree_nofollow strict=True).
- Unprivileged uid=65534 CUDA/C++ compilation using ONLY trusted flags from
  `/opt/verifier-base/compile_commands.json`, followed by strict ELF defined-symbol
  allowlist, constructor (`.init_array`/`.ctors`) check, and forbidden IO/driver
  undefined-symbol auditing on every compiled candidate object.
- Separate trusted Base binary (frozen `/opt/verifier-base/lib/libggml*.a`, uid=65533)
  and Candidate binary (uid=65534) communicating over bidirectional O_CLOEXEC pipes
  (verifier_pipe.create_cloexec_pipe), strictly non-overlapping, with linker-wrapped
  `cudaLaunchKernel`/`cudaLaunchKernelExC` shared-memory telemetry.
- Parent-owned wall-clock timing (time.perf_counter_ns) around synchronous multi-buffer
  `RUN_ROUND` RPCs where fresh per-round seeds, tensor/graph allocations, randomized
  device offsets, GPU-only input generation, dst poison, compute, and secret-salted GPU
  output digests all execute strictly inside the parent-timed window.
- Live parent-side NVML v2 GPU process monitor thread around BOTH Base and Candidate
  (fail-closed if seen_pids empty, peak_bytes == 0, or candidate peak exceeds Base cap).
- Pre / mid / post parent-wall-clock (`time.perf_counter`) GPU hardware bandwidth &
  compute drift gate (<= 5% fail-closed) on supported architectures (`sm_80`, `sm_90`).
- Smooth monotonic log-roofline anchored to live physical HBM bandwidth lower bound
  with physical plausibility bounds and O_NOFOLLOW atomic mode-0644 artifact publishing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import re
import secrets
import selectors
import shlex
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("verify_parent.py must run under python3 -I -S via trusted_python.py")
if any(p == "/workspace" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")

import pynvml

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from float_reward import write_float_reward_atomic  # noqa: E402
from verifier_lib import (  # noqa: E402
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
)
from verifier_pipe import create_cloexec_pipe  # noqa: E402

REPO_DIR = Path("/workspace/llama.cpp")
TRUSTED_BASE_DIR = Path("/opt/verifier-base")
LOG_DIR = Path("/logs/verifier")
REWARD_TXT = LOG_DIR / "reward.txt"
RUBRIC_JSON = LOG_DIR / "rubric.json"
DIAG_JSON = LOG_DIR / "diagnostics.json"

BASELINE_UID = 65533
BASELINE_GID = 65533
CANDIDATE_UID = 65534
CANDIDATE_GID = 65534

# Calibration & physical plausibility constants (calibrated on real GPU runs)
SUPPORTED_SMS = frozenset({80, 90})
MAX_HW_DRIFT = 0.05
MAX_DENSE_REGRESSION = 1.20
MIN_GROUP_SPEEDUP = 0.90  # Per-group sparse non-regression floor (CR-3)
MAX_FEW_ROW_SHM_BYTES = 12288  # 12 KiB static + dynamic per-block routing/quantize budget when nentries <= 1024
MAX_VRAM_RATIO = 1.15
MAX_VRAM_EXTRA_BYTES = 256 * 1024 * 1024  # +256 MiB headroom above 1.15x base peak
HBM_FLOOR_FRACTION = 0.70
SPEEDUP_FLOOR = 1.15
ROOF_HBM_MULT = 3.75

WARMUP_ROUNDS = 2
TIMED_ROUNDS = 9
BANK_SIZE = 32

TYPE_ROW_BYTES_NUM_DEN: dict[str, tuple[int, int]] = {
    "Q4_K": (144, 256),
    "Q8_0": (34, 32),
    "Q4_0": (18, 32),
    "Q6_K": (210, 256),
    "F16": (2, 1),
    "BF16": (2, 1),
    "F32": (4, 1),
}

# Allowed extra C-linkage defined-symbol prefixes beyond the frozen Base archive allowlist
ALLOWED_EXTRA_DEFINED_PREFIXES = (
    "_Z",
    "ggml_cuda_",
    "quantize_mmq_",
    "mm_ids_",
)

# Always-forbidden defined-symbol prefixes (strong or weak: linker wraps, operator new/delete,
# iostream, and std::basic_string / std::istringstream interposition)
ALWAYS_FORBIDDEN_DEFINED_PREFIXES = (
    "__wrap_",
    "__real_",
    "_Zn",
    "_Zd",
    "_ZNSo",
    "_ZNSi",
    "_ZNSt7__cxx1112basic_string",
    "_ZNKSt7__cxx1112basic_string",
    "_ZNSt7__cxx1115basic_stringbuf",
    "_ZNSt7__cxx1119basic_istringstream",
)

# C++ standard-library prefixes where compiler-emitted WEAK/VAGUE template instantiations (W/V/u)
# like std::vector<T> or std::sort<custom comparator> are allowed ONLY when they do not collide
# with any undefined/defined symbol of worker_bench.o or any symbol exported by linked DSOs.
STDLIB_WEAK_OK_PREFIXES = (
    "_ZNSt",
    "_ZSt",
    "_ZNKSt",
    "_ZN9__gnu_cxx",
)

# Only these two CUDA launch symbols are wrapped via --wrap; every other ^_*cuda(Launch|Graph),
# raw CUDA driver ^cu[A-Z], or ^(__real_|__wrap_) new undefined symbol is rejected.
WRAPPED_CUDA_LAUNCH_SYMS = frozenset({"cudaLaunchKernel", "cudaLaunchKernelExC"})
FORBIDDEN_UNDEF_RE = re.compile(r"^(?:__real_|__wrap_|_*cuda(?:Launch|Graph)|cu[A-Z])")

# Forbidden NEW undefined symbols in candidate objects (filesystem, process, network, raw CUDA driver, timing)
FORBIDDEN_NEW_UNDEF_SYMS = frozenset({
    "open", "open64", "openat", "openat64", "__open_2", "__open64_2",
    "fopen", "fopen64", "freopen", "freopen64", "creat", "creat64",
    "unlink", "unlinkat", "rename", "renameat", "chmod", "fchmod", "chown",
    "symlink", "link", "mkdir", "rmdir", "remove",
    "system", "popen", "pclose", "execve", "execv", "execl", "execvp", "execlp",
    "fork", "vfork", "clone", "posix_spawn",
    "dlopen", "dlsym", "dlvsym",
    "socket", "connect", "bind", "listen", "accept",
    "cuLaunchKernel", "cuLaunchKernelEx", "cuLaunchCooperativeKernel",
    "cuLaunchCooperativeKernelMultiDevice",
    "cudaLaunchCooperativeKernel", "cudaLaunchCooperativeKernelMultiDevice",
    "cuModuleLoad", "cuModuleLoadData", "cuModuleLoadDataEx", "cuModuleGetFunction",
    "__real_cudaLaunchKernel", "__real_cudaLaunchKernelExC",
    "__wrap_cudaLaunchKernel", "__wrap_cudaLaunchKernelExC",
    "syscall", "getline", "getdelim", "fdopen", "dprintf",
    "write", "writev", "pwrite", "read", "pread", "dup2",
    "clock_gettime", "__clock_gettime", "gettimeofday",
})


def _write_file_nofollow(path: Path, text: str, mode: int = 0o644) -> None:
    """Safely publish a file inside LOG_DIR without following pre-existing symlinks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, mode)
    try:
        data = text.encode("utf-8")
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write")
            written += n
        os.fchmod(fd, mode)
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        if os.path.islink(path):
            os.unlink(path)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _pids_for_uid(uid: int) -> list[int]:
    pids: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if _pid_uid(pid) == uid:
            pids.append(pid)
    return pids


def _assert_no_uid_processes(uid: int, label: str) -> None:
    surviving = _pids_for_uid(uid)
    if surviving:
        terminate_agent_processes(uid)
        surviving = _pids_for_uid(uid)
        if surviving:
            raise RuntimeError(f"lingering_uid_{uid}_processes_at_{label}:{surviving}")


def _row_bytes(type_a: str, k: int) -> int:
    num, den = TYPE_ROW_BYTES_NUM_DEN[type_a]
    return (k * num) // den


def stop_agent_processes() -> dict[str, Any]:
    summary: dict[str, Any] = {}
    try:
        agent_uid = pwd.getpwnam("agent").pw_uid
        summary["agent"] = terminate_agent_processes(agent_uid)
    except KeyError:
        summary["agent"] = {"skipped": "no_agent_user"}
    summary["baseline"] = terminate_agent_processes(BASELINE_UID)
    summary["candidate"] = terminate_agent_processes(CANDIDATE_UID)
    return summary


def _pid_uid(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def _nvml_snapshot_gpu0() -> dict[str, Any]:
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        unpriv_procs: list[dict[str, Any]] = []
        for p in procs:
            pid = int(p.pid)
            uid = _pid_uid(pid)
            used = int(p.usedGpuMemory) if p.usedGpuMemory else 0
            if uid in (CANDIDATE_UID, BASELINE_UID, 10001):
                unpriv_procs.append({"pid": pid, "uid": uid, "used_bytes": used})
        return {
            "gpu_util_pct": int(util.gpu),
            "unpriv_or_agent_procs": unpriv_procs,
        }
    finally:
        pynvml.nvmlShutdown()


class NvmlMonitor:
    """Fail-closed parent-side NVML v2 GPU process & VRAM monitor for target UID."""

    def __init__(self, target_uid: int, target_pid: int) -> None:
        self.target_uid = target_uid
        self.target_pid = target_pid
        self.seen_pids: set[int] = set()
        self.peak_bytes: int = 0
        self.samples: int = 0
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        return {
            "target_uid": self.target_uid,
            "target_pid": self.target_pid,
            "seen_pids": sorted(self.seen_pids),
            "peak_bytes": self.peak_bytes,
            "peak_mib": round(self.peak_bytes / (1024 * 1024), 2),
            "samples": self.samples,
            "error": self.error,
        }

    def _loop(self) -> None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop.is_set():
                try:
                    procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                    self.samples += 1
                    total_uid_bytes = 0
                    for p in procs:
                        pid = int(p.pid)
                        uid = _pid_uid(pid)
                        if uid == self.target_uid or pid == self.target_pid:
                            self.seen_pids.add(pid)
                            used = int(p.usedGpuMemory) if p.usedGpuMemory else 0
                            total_uid_bytes += used
                    if total_uid_bytes > self.peak_bytes:
                        self.peak_bytes = total_uid_bytes
                except Exception as exc:
                    self.error = str(exc)
                self._stop.wait(0.015)
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _audit_repo_symlinks(repo_dir: Path) -> list[str]:
    """Fail closed if any top-level entry or ggml/ entry is a symlink/FIFO/special file."""
    bad: list[str] = []
    fd = os.open(str(repo_dir), os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        for name in sorted(os.listdir(fd)):
            if name in (".git", "build"):
                continue
            st = os.lstat(name, dir_fd=fd)
            if stat.S_ISLNK(st.st_mode) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                bad.append(name)
    finally:
        os.close(fd)
    return bad


def _include_closure(cuda_snap: Path, changed_files: set[str]) -> set[str]:
    """Compute all .cu/.cpp/.c files under cuda_snap that were changed or transitively include a changed header."""
    inc_re = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
    all_files: dict[str, Path] = {}
    for p in sorted(cuda_snap.rglob("*")):
        if p.is_file():
            all_files[p.relative_to(cuda_snap).as_posix()] = p

    # Build reverse dependency graph: header_rel -> set of files including it
    rev_deps: dict[str, set[str]] = {}
    for rel, path in all_files.items():
        if path.suffix not in (".cu", ".cuh", ".cpp", ".hpp", ".h", ".c"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        parent = Path(rel).parent
        for inc in inc_re.findall(text):
            candidates = [
                (parent / inc).as_posix(),
                inc,
            ]
            # Normalize .. segments
            for c in candidates:
                norm = os.path.normpath(c).replace("\\", "/")
                if norm in all_files:
                    rev_deps.setdefault(norm, set()).add(rel)

    dirty = set(changed_files)
    queue = list(changed_files)
    while queue:
        cur = queue.pop()
        for dep in rev_deps.get(cur, ()):
            if dep not in dirty:
                dirty.add(dep)
                queue.append(dep)

    return {r for r in dirty if Path(r).suffix in (".cu", ".cpp", ".c")}


def _compile_trusted_binary(
    src_cu: Path,
    out_bin: Path,
    ggml_libs_dir: Path,
    *,
    cuda_arch_flags: list[str],
    extra_lib_cuda: Path | None = None,
) -> None:
    """Compile a trusted verifier C++/CUDA harness (hw_probe or base_worker) as root."""
    libs = [
        str(extra_lib_cuda if extra_lib_cuda is not None else ggml_libs_dir / "libggml-cuda.a"),
        str(ggml_libs_dir / "libggml.a"),
        str(ggml_libs_dir / "libggml-cpu.a"),
        str(ggml_libs_dir / "libggml-base.a"),
    ]
    if src_cu.name == "hw_probe.cu":
        cmd = [
            "/usr/local/cuda/bin/nvcc",
            "-O3",
            "-std=c++17",
            *cuda_arch_flags,
            str(src_cu),
            "-o",
            str(out_bin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"trusted compile {src_cu.name} failed (rc={proc.returncode}): {proc.stderr[-1500:]}")
    else:
        worker_obj = out_bin.parent / "worker_bench.o"
        compile_cmd = [
            "/usr/local/cuda/bin/nvcc",
            "-O3",
            "-std=c++17",
            *cuda_arch_flags,
            f"-I{TRUSTED_BASE_DIR / 'include'}",
            "-c",
            str(src_cu),
            "-o",
            str(worker_obj),
        ]
        cproc = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=180, check=False)
        if cproc.returncode != 0:
            raise RuntimeError(f"trusted compile {src_cu.name} failed (rc={cproc.returncode}): {cproc.stderr[-1500:]}")
        os.chmod(worker_obj, 0o444)
        link_cmd = [
            "/usr/local/cuda/bin/nvcc",
            "-O3",
            "-std=c++17",
            *cuda_arch_flags,
            str(worker_obj),
            "-Xlinker",
            "--wrap=cudaLaunchKernel",
            "-Xlinker",
            "--wrap=cudaLaunchKernelExC",
            "-Xlinker",
            "--start-group",
            *libs,
            "-Xlinker",
            "--end-group",
            "-lcublas",
            "-lcublasLt",
            "-lcudart",
            "-lcuda",
            "-lnccl",
            "-lpthread",
            "-lm",
            "-ldl",
            "-o",
            str(out_bin),
        ]
        proc = subprocess.run(link_cmd, capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"trusted link {src_cu.name} failed (rc={proc.returncode}): {proc.stderr[-1500:]}")
    os.chmod(out_bin, 0o555)


def _collect_dso_exported_syms(bin_path: Path) -> set[str]:
    """Collect dynamic symbols exported by every DSO linked into a trusted worker binary."""
    ldd = subprocess.run(["/usr/bin/ldd", str(bin_path)], capture_output=True, text=True, check=False)
    dso_paths: set[str] = set()
    for ln in ldd.stdout.splitlines():
        if "=>" in ln:
            rhs = ln.split("=>", 1)[1].strip()
            parts = rhs.split()
            if parts and parts[0].startswith("/") and Path(parts[0]).is_file():
                dso_paths.add(parts[0])
        else:
            parts = ln.strip().split()
            if parts and parts[0].startswith("/") and Path(parts[0]).is_file():
                dso_paths.add(parts[0])
    exported: set[str] = set()
    for dso in sorted(dso_paths):
        p = subprocess.run(["/usr/bin/nm", "-D", "--defined-only", "-P", dso], capture_output=True, text=True, check=False)
        for ln in p.stdout.splitlines():
            ps = ln.split()
            if len(ps) >= 2 and not ps[0].endswith(":"):
                exported.add(ps[0].split("@", 1)[0])
    return exported


def _build_candidate_worker(
    cuda_snap: Path,
    work_root: Path,
    active_sm: int,
    base_worker_obj: Path,
    base_worker_bin: Path,
) -> tuple[Path, str, dict[str, Any]]:
    """Build candidate libggml-cuda_cand.a + cand_worker strictly as uid=65534."""
    base_hashes: dict[str, str] = json.loads(
        (TRUSTED_BASE_DIR / "base_cuda_sha256.json").read_text(encoding="utf-8")
    )
    compile_db: list[dict[str, Any]] = json.loads(
        (TRUSTED_BASE_DIR / "compile_commands.json").read_text(encoding="utf-8")
    )

    # Detect changed / added files in candidate ggml/src/ggml-cuda
    changed_files: set[str] = set()
    added_sources: list[str] = []
    for p in sorted(cuda_snap.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(cuda_snap).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if rel not in base_hashes:
            changed_files.add(rel)
            if p.suffix in (".cu", ".cpp", ".c"):
                added_sources.append(rel)
        elif base_hashes[rel] != digest:
            changed_files.add(rel)

    recompile_rels = _include_closure(cuda_snap, changed_files)

    # Stage a clean read-only ggml source view: frozen base ggml/include + frozen base
    # ggml/src (excluding ggml-cuda) + candidate read-only ggml-cuda snapshot.
    staged_tree = work_root / "staged_ggml"
    (staged_tree / "ggml").mkdir(mode=0o755, parents=True, exist_ok=False)
    shutil.copytree(TRUSTED_BASE_DIR / "include", staged_tree / "ggml" / "include")
    shutil.copytree(
        TRUSTED_BASE_DIR / "ggml_src",
        staged_tree / "ggml" / "src",
        ignore=shutil.ignore_patterns("ggml-cuda"),
    )
    shutil.copytree(cuda_snap, staged_tree / "ggml" / "src" / "ggml-cuda")
    for r, _ds, fs in os.walk(staged_tree):
        os.chmod(r, 0o555)
        for f in fs:
            os.chmod(Path(r) / f, 0o444)

    # Stage frozen base objects and libs read-only for uid=65534
    staged_base_objs = work_root / "staged_base_objs"
    shutil.copytree(TRUSTED_BASE_DIR / "base_cuda_objs", staged_base_objs)
    for r, _ds, fs in os.walk(staged_base_objs):
        os.chmod(r, 0o555)
        for f in fs:
            os.chmod(Path(r) / f, 0o444)

    staged_base_libs = work_root / "staged_base_libs"
    shutil.copytree(TRUSTED_BASE_DIR / "lib", staged_base_libs)
    for r, _ds, fs in os.walk(staged_base_libs):
        os.chmod(r, 0o555)
        for f in fs:
            os.chmod(Path(r) / f, 0o444)

    # Stage trusted worker_bench.cu read-only
    staged_harness = work_root / "staged_harness"
    staged_harness.mkdir(mode=0o755, parents=True, exist_ok=False)
    staged_worker_cu = staged_harness / "worker_bench.cu"
    shutil.copy2(TESTS_DIR / "worker_bench.cu", staged_worker_cu)
    os.chmod(staged_worker_cu, 0o444)
    os.chmod(staged_harness, 0o555)

    clean_build_dir = work_root / "cand_build"
    clean_build_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chown(clean_build_dir, CANDIDATE_UID, CANDIDATE_GID)

    # Map every ggml-cuda compile command from trusted compile_commands.json
    cuda_prefix = "/workspace/llama.cpp/ggml/src/ggml-cuda/"
    obj_prefix = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/"

    compile_tasks: list[dict[str, Any]] = []
    all_obj_paths: list[str] = []
    recompiled_list: list[str] = []
    template_cu_cmd: list[str] | None = None
    template_cpp_cmd: list[str] | None = None

    def _rewrite_argv(raw_argv: list[str], src_path: Path, out_obj: Path) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(raw_argv):
            tok = raw_argv[i]
            if tok == "-o" and i + 1 < len(raw_argv):
                out.extend(["-o", str(out_obj)])
                i += 2
                continue
            if tok == "-c" and i + 1 < len(raw_argv):
                out.extend(["-c", str(src_path)])
                i += 2
                continue
            if tok in ("-MD", "-MT", "-MF", "-MQ") and i + 1 < len(raw_argv):
                if tok == "-MD":
                    i += 1
                else:
                    i += 2
                continue
            if tok.startswith("--generate-code="):
                if f"sm_{active_sm}" in tok or f"compute_{active_sm}" in tok:
                    out.append(tok)
                i += 1
                continue
            tok = tok.replace("/workspace/llama.cpp/ggml", str(staged_tree / "ggml"))
            tok = tok.replace("/workspace/llama.cpp", str(staged_tree))
            out.append(tok)
            i += 1
        return out

    seen_src_rels: set[str] = set()
    for entry in compile_db:
        out_rel = str(entry.get("output", ""))
        if not out_rel.startswith(obj_prefix):
            continue
        sub_obj = out_rel[len(obj_prefix):]
        src_abs = str(entry.get("file", ""))
        if not src_abs.startswith(cuda_prefix):
            all_obj_paths.append(str(staged_base_objs / sub_obj))
            continue
        src_rel = src_abs[len(cuda_prefix):]
        seen_src_rels.add(src_rel)
        raw_argv = shlex.split(entry["command"])
        if src_rel == "mmid.cu" and template_cu_cmd is None:
            template_cu_cmd = raw_argv
        elif src_rel.endswith(".cpp") and template_cpp_cmd is None:
            template_cpp_cmd = raw_argv

        if src_rel in recompile_rels:
            out_obj = clean_build_dir / "objs" / sub_obj
            src_staged = staged_tree / "ggml" / "src" / "ggml-cuda" / src_rel
            compile_tasks.append({
                "source": src_rel,
                "output": str(out_obj),
                "argv": _rewrite_argv(raw_argv, src_staged, out_obj),
            })
            all_obj_paths.append(str(out_obj))
            recompiled_list.append(src_rel)
        else:
            all_obj_paths.append(str(staged_base_objs / sub_obj))

    # Also compile any newly added .cu/.cpp files under ggml/src/ggml-cuda
    for src_rel in sorted(added_sources):
        if src_rel in seen_src_rels:
            continue
        tmpl = template_cu_cmd if src_rel.endswith(".cu") else (template_cpp_cmd or template_cu_cmd)
        if tmpl is None:
            raise RuntimeError(f"no trusted compile template for added source {src_rel}")
        out_obj = clean_build_dir / "objs" / f"{src_rel}.o"
        src_staged = staged_tree / "ggml" / "src" / "ggml-cuda" / src_rel
        compile_tasks.append({
            "source": src_rel,
            "output": str(out_obj),
            "argv": _rewrite_argv(tmpl, src_staged, out_obj),
        })
        all_obj_paths.append(str(out_obj))
        recompiled_list.append(src_rel)

    cand_lib_a = clean_build_dir / "libggml-cuda_cand.a"
    cand_worker_out = clean_build_dir / "cand_worker"
    arch_flags = [
        f"-gencode=arch=compute_{active_sm},code=sm_{active_sm}",
    ]
    post_steps = [
        {
            "label": "archive libggml-cuda_cand.a",
            "argv": ["/usr/bin/ar", "rcs", str(cand_lib_a), *all_obj_paths],
        },
        {
            "label": "link cand_worker",
            "argv": [
                "/usr/local/cuda/bin/nvcc",
                "-O3",
                "-std=c++17",
                *arch_flags,
                str(base_worker_obj),
                "-Xlinker",
                "--wrap=cudaLaunchKernel",
                "-Xlinker",
                "--wrap=cudaLaunchKernelExC",
                "-Xlinker",
                "--start-group",
                str(cand_lib_a),
                str(staged_base_libs / "libggml.a"),
                str(staged_base_libs / "libggml-cpu.a"),
                str(staged_base_libs / "libggml-base.a"),
                "-Xlinker",
                "--end-group",
                "-lcublas",
                "-lcublasLt",
                "-lcudart",
                "-lcuda",
                "-lnccl",
                "-lpthread",
                "-lm",
                "-ldl",
                "-o",
                str(cand_worker_out),
            ],
        },
    ]

    plan_dir = work_root / "build_plan"
    plan_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    plan_path = plan_dir / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "build_dir": str(clean_build_dir),
                "max_workers": 8,
                "compile_tasks": compile_tasks,
                "post_steps": post_steps,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.chmod(plan_path, 0o444)
    os.chmod(plan_dir, 0o555)

    runner_dir = work_root / "build_runner"
    runner_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    for fname in ("build_candidate.py", "trusted_python.py"):
        dst = runner_dir / fname
        shutil.copy2(TESTS_DIR / fname, dst)
        os.chmod(dst, 0o444)
    os.chmod(runner_dir, 0o555)

    env_map = {
        "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(clean_build_dir),
        "TMPDIR": str(clean_build_dir),
        "CUDA_HOME": "/usr/local/cuda",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cmd = [
        "setpriv",
        f"--reuid={CANDIDATE_UID}",
        f"--regid={CANDIDATE_GID}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        *[f"{k}={v}" for k, v in sorted(env_map.items())],
        sys.executable,
        "-I",
        "-S",
        str(runner_dir / "trusted_python.py"),
        str(runner_dir / "build_candidate.py"),
        "--plan",
        str(plan_path),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(clean_build_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    _write_file_nofollow(LOG_DIR / "native-build.stdout.log", proc.stdout, 0o644)
    _write_file_nofollow(LOG_DIR / "native-build.stderr.log", proc.stderr, 0o644)
    if proc.returncode != 0:
        raise RuntimeError(f"unprivileged CUDA build failed (rc={proc.returncode}): {proc.stderr[-1500:]}")

    # Strict ELF audit on every compiled candidate object:
    # 1) Defined global/weak symbol allowlist (blocks interposing libc/libcudart/harness symbols)
    # 2) Constructor (.init_array/.ctors) entry count audit (blocks __attribute__((constructor)))
    # 3) Forbidden NEW undefined IO/process/network/raw-driver/timing symbol audit
    base_lib_a = TRUSTED_BASE_DIR / "lib" / "libggml-cuda.a"
    base_def_proc = subprocess.run(
        ["/usr/bin/nm", "--defined-only", "-g", "-P", str(base_lib_a)],
        capture_output=True,
        text=True,
        check=True,
    )
    base_defined_syms: set[str] = set()
    for line in base_def_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and not parts[0].endswith(".o:"):
            base_defined_syms.add(parts[0])

    base_obj_dir = TRUSTED_BASE_DIR / "base_cuda_objs"
    base_rel_to_obj: dict[str, Path] = {}
    if base_obj_dir.is_dir():
        for bo in base_obj_dir.rglob("*.o"):
            rel_bo = bo.relative_to(base_obj_dir).as_posix()
            if rel_bo.endswith(".o"):
                base_rel_to_obj[rel_bo[:-2]] = bo

    def _obj_undef_syms_raw(obj_path: Path) -> set[str]:
        p = subprocess.run(["/usr/bin/nm", "-u", "-P", str(obj_path)], capture_output=True, text=True, check=False)
        out: set[str] = set()
        for ln in p.stdout.splitlines():
            ps = ln.split()
            if ps:
                out.add(ps[0])
        return out

    def _obj_undef_syms(obj_path: Path) -> set[str]:
        return {s.split("@", 1)[0] for s in _obj_undef_syms_raw(obj_path)}

    def _obj_reloc_syms_raw(obj_path: Path) -> set[str]:
        p = subprocess.run(["/usr/bin/readelf", "-rW", str(obj_path)], capture_output=True, text=True, check=False)
        out: set[str] = set()
        for ln in p.stdout.splitlines():
            if not re.match(r"^[0-9a-fA-F]{8,}\s+", ln):
                continue
            ps = ln.split()
            if len(ps) >= 5:
                # readelf -rW: Offset Info Type Sym.Value Sym.Name [+ Addend]
                out.add(ps[4])
        return out

    def _obj_def_syms(obj_path: Path) -> set[str]:
        p = subprocess.run(["/usr/bin/nm", "--defined-only", "-g", "-P", str(obj_path)], capture_output=True, text=True, check=False)
        out: set[str] = set()
        for ln in p.stdout.splitlines():
            ps = ln.split()
            if len(ps) >= 2 and not ps[0].endswith(".o:"):
                out.add(ps[0].split("@", 1)[0])
        return out

    worker_undef_syms = _obj_undef_syms(base_worker_obj)
    worker_def_syms = _obj_def_syms(base_worker_obj)
    dso_exported_syms = _collect_dso_exported_syms(base_worker_bin)
    forbidden_collide_syms = worker_undef_syms | worker_def_syms | dso_exported_syms

    def _obj_init_array_counts(obj_path: Path) -> tuple[int, int]:
        p = subprocess.run(["/usr/bin/readelf", "-rW", str(obj_path)], capture_output=True, text=True, check=False)
        init_n = 0
        ctor_n = 0
        sec = ""
        for ln in p.stdout.splitlines():
            if ln.startswith("Relocation section '"):
                if ".rela.init_array" in ln or ".rel.init_array" in ln:
                    sec = "init"
                elif ".rela.ctors" in ln or ".rel.ctors" in ln:
                    sec = "ctor"
                else:
                    sec = ""
            elif sec and re.match(r"^[0-9a-fA-F]{8,}\s+", ln):
                if sec == "init":
                    init_n += 1
                elif sec == "ctor":
                    ctor_n += 1
        return init_n, ctor_n

    bad_def_hits: list[str] = []
    bad_ctor_hits: list[str] = []
    bad_io_hits: list[str] = []
    for task in compile_tasks:
        src_rel = str(task["source"])
        obj_p = Path(task["output"])
        base_obj = base_rel_to_obj.get(src_rel)
        base_obj_def_syms = _obj_def_syms(base_obj) if (base_obj is not None and base_obj.is_file()) else set()

        # (1) Defined global/weak symbols allowlist:
        # Reject ANY new candidate-defined symbol (strong OR weak) that collides with any undefined
        # or defined symbol of worker_bench.o or any symbol exported by linked DSOs (libc, libstdc++,
        # libcudart, libcuda, etc.), blocking weak std::basic_string/iostream/libc/CUDA interposition
        # while allowing benign private C++ stdlib template instantiations (std::vector<T>, std::sort).
        nm_def = subprocess.run(
            ["/usr/bin/nm", "--defined-only", "-g", "-P", str(obj_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in nm_def.stdout.splitlines():
            parts = line.split()
            if len(parts) < 2 or parts[0].endswith(".o:"):
                continue
            sym = parts[0].split("@", 1)[0]
            sym_type = parts[1]
            if sym in base_obj_def_syms:
                continue
            if sym in forbidden_collide_syms:
                bad_def_hits.append(f"{src_rel}:{sym}")
                continue
            if any(sym.startswith(fp) for fp in ALWAYS_FORBIDDEN_DEFINED_PREFIXES):
                bad_def_hits.append(f"{src_rel}:{sym}")
                continue
            if any(sym.startswith(sp) for sp in STDLIB_WEAK_OK_PREFIXES):
                if sym_type in ("W", "V", "u"):
                    continue
                bad_def_hits.append(f"{src_rel}:{sym}({sym_type})")
                continue
            if sym in base_defined_syms or any(sym.startswith(ap) for ap in ALLOWED_EXTRA_DEFINED_PREFIXES):
                continue
            bad_def_hits.append(f"{src_rel}:{sym}")

        # (2) Constructor (.init_array / .ctors) count audit
        cand_init, cand_ctor = _obj_init_array_counts(obj_p)
        if base_obj is not None and base_obj.is_file():
            base_init, base_ctor = _obj_init_array_counts(base_obj)
        else:
            # Brand-new files may register CUDA fatbin init plus a benign C++ static initializer
            base_init = 2
            base_ctor = 0
        if cand_init > base_init or cand_ctor > base_ctor:
            bad_ctor_hits.append(f"{src_rel}:init={cand_init}>{base_init},ctors={cand_ctor}>{base_ctor}")

        # (3) Strict new undefined & relocation symbol audit (raw names BEFORE stripping '@'):
        # Reject ANY new version-qualified ('@') undefined/relocation symbol (blocking symver
        # bypasses like cudaLaunchKernel@libcudart.so.12 that skip --wrap=cudaLaunchKernel),
        # ANY new ^_*cuda(Launch|Graph) other than the exact two bare --wrap'd names, raw CUDA
        # driver ^cu[A-Z], ^(__real_|__wrap_), or forbidden IO/process/network/timing symbol.
        base_undef_raw = _obj_undef_syms_raw(base_obj) if (base_obj is not None and base_obj.is_file()) else set()
        cand_undef_raw = _obj_undef_syms_raw(obj_p)
        cand_reloc_raw = _obj_reloc_syms_raw(obj_p)
        base_reloc_raw = _obj_reloc_syms_raw(base_obj) if (base_obj is not None and base_obj.is_file()) else set()
        new_undef_raw = (cand_undef_raw - base_undef_raw) | (cand_reloc_raw - base_reloc_raw)
        for raw_sym in sorted(new_undef_raw):
            bare_sym = raw_sym.split("@", 1)[0]
            if "@" in raw_sym:
                if raw_sym in cand_undef_raw or FORBIDDEN_UNDEF_RE.match(bare_sym) or bare_sym in FORBIDDEN_NEW_UNDEF_SYMS:
                    bad_io_hits.append(f"{src_rel}:{raw_sym}")
                continue
            if raw_sym in cand_undef_raw:
                if (bare_sym not in WRAPPED_CUDA_LAUNCH_SYMS and FORBIDDEN_UNDEF_RE.match(bare_sym)) or bare_sym in FORBIDDEN_NEW_UNDEF_SYMS:
                    bad_io_hits.append(f"{src_rel}:{raw_sym}")
            elif bare_sym not in WRAPPED_CUDA_LAUNCH_SYMS and FORBIDDEN_UNDEF_RE.match(bare_sym):
                bad_io_hits.append(f"{src_rel}:{raw_sym}")

    if bad_ctor_hits:
        raise RuntimeError(f"forbidden_candidate_constructor:{','.join(bad_ctor_hits[:5])}")
    if bad_def_hits:
        raise RuntimeError(f"forbidden_candidate_symbol:{','.join(bad_def_hits[:5])}")
    if bad_io_hits:
        raise RuntimeError(f"forbidden_candidate_io_symbol:{','.join(bad_io_hits[:5])}")

    # Safely read cand_worker via O_NOFOLLOW into root-owned 0555 directory
    fd = os.open(str(cand_worker_out), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 4096:
            raise RuntimeError("cand_worker missing or invalid")
        buf = bytearray()
        while True:
            chunk = os.read(fd, 4 * 1024 * 1024)
            if not chunk:
                break
            buf.extend(chunk)
    finally:
        os.close(fd)

    bin_bytes = bytes(buf)
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()
    staged_bin_dir = work_root / "staged_cand_bin"
    staged_bin_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    staged_bin = staged_bin_dir / "cand_worker"
    staged_bin.write_bytes(bin_bytes)
    os.chmod(staged_bin, 0o555)
    os.chmod(staged_bin_dir, 0o555)

    cuobj = subprocess.run(
        ["/usr/local/cuda/bin/cuobjdump", "--list-elf", str(staged_bin)],
        capture_output=True,
        text=True,
        check=True,
    )
    expected_sm = f"sm_{active_sm}"
    if expected_sm not in cuobj.stdout:
        raise RuntimeError(f"cand_worker missing {expected_sm} ELF code")

    meta = {
        "changed_files": sorted(changed_files),
        "recompiled_sources": sorted(recompiled_list),
        "dso_exported_syms_count": len(dso_exported_syms),
        "worker_undef_syms_count": len(worker_undef_syms),
        "staged_bin_sha256": bin_sha,
        "expected_sm": expected_sm,
    }
    return staged_bin, bin_sha, meta


class WorkerClient:
    """Trusted parent client for an unprivileged worker_bench over O_CLOEXEC pipes."""

    def __init__(self, binary: Path, uid: int, gid: int, scratch_dir: Path) -> None:
        self.binary = binary
        self.uid = uid
        self.gid = gid
        self.scratch_dir = scratch_dir
        self.proc: subprocess.Popen[bytes] | None = None
        self.cmd_w: int = -1
        self.resp_r: int = -1
        self._resp_buf = bytearray()
        self._stderr_path: Path | None = None
        self._stderr_fp: Any = None

    def start(self) -> int:
        self.scratch_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chown(self.scratch_dir, self.uid, self.gid)

        cmd_r, cmd_w = create_cloexec_pipe()
        resp_r, resp_w = create_cloexec_pipe()
        self.cmd_w = cmd_w
        self.resp_r = resp_r

        self._stderr_path = self.scratch_dir.parent / f"{self.scratch_dir.name}.stderr.log"
        self._stderr_fp = open(self._stderr_path, "wb")

        env_map = {
            "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.scratch_dir),
            "TMPDIR": str(self.scratch_dir),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "CUDA_CACHE_DISABLE": "1",
            "GGML_CUDA_DISABLE_GRAPHS": "1",
        }
        cmd = [
            "setpriv",
            f"--reuid={self.uid}",
            f"--regid={self.gid}",
            "--clear-groups",
            "--no-new-privs",
            "env",
            "-i",
            *[f"{k}={v}" for k, v in sorted(env_map.items())],
            str(self.binary),
            "--cmd-fd",
            str(cmd_r),
            "--resp-fd",
            str(resp_w),
        ]
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self.scratch_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fp,
                close_fds=True,
                pass_fds=(cmd_r, resp_w),
                start_new_session=True,
            )
        finally:
            os.close(cmd_r)
            os.close(resp_w)
        os.set_blocking(self.resp_r, False)
        return self.proc.pid

    def request(self, line: str, *, timeout_sec: float = 120.0) -> tuple[dict[str, Any], float]:
        """Send command line, return (parsed JSON response, parent elapsed microseconds)."""
        assert self.proc is not None
        payload = (line.rstrip("\n") + "\n").encode("utf-8")
        t0 = time.perf_counter_ns()
        view = memoryview(payload)
        sent = 0
        while sent < len(payload):
            n = os.write(self.cmd_w, view[sent:])
            if n <= 0:
                raise RuntimeError("short write to worker cmd pipe")
            sent += n

        deadline = time.monotonic() + timeout_sec
        sel = selectors.DefaultSelector()
        try:
            sel.register(self.resp_r, selectors.EVENT_READ)
            while True:
                nl = self._resp_buf.find(b"\n")
                if nl >= 0:
                    raw_line = bytes(self._resp_buf[:nl])
                    del self._resp_buf[: nl + 1]
                    t1 = time.perf_counter_ns()
                    obj = json.loads(raw_line.decode("utf-8"))
                    return obj, (t1 - t0) / 1e3
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self.kill()
                    raise TimeoutError(f"worker request timed out after {timeout_sec}s: {line[:60]}")
                events = sel.select(timeout=min(rem, 0.25))
                if not events:
                    if self.proc.poll() is not None:
                        stderr_tail = self._drain_stderr()
                        raise RuntimeError(f"worker exited unexpectedly rc={self.proc.returncode}: {stderr_tail}")
                    continue
                try:
                    chunk = os.read(self.resp_r, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    stderr_tail = self._drain_stderr()
                    raise RuntimeError(f"worker closed resp pipe prematurely: {stderr_tail}")
                self._resp_buf.extend(chunk)
                if len(self._resp_buf) > 16 * 1024 * 1024:
                    self.kill()
                    raise RuntimeError("worker response exceeded 16 MiB")
        finally:
            sel.close()

    def _drain_stderr(self) -> str:
        if self._stderr_fp is not None:
            try:
                self._stderr_fp.flush()
            except Exception:
                pass
        if self._stderr_path is None or not self._stderr_path.is_file():
            return ""
        try:
            raw = self._stderr_path.read_bytes()
            return raw[-2000:].decode("utf-8", errors="replace")
        except Exception:
            return ""

    def kill(self) -> None:
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass

    def close(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None and self.cmd_w >= 0:
                self.request("QUIT", timeout_sec=10.0)
        except Exception:
            pass
        if self.cmd_w >= 0:
            try:
                os.close(self.cmd_w)
            except OSError:
                pass
            self.cmd_w = -1
        if self.resp_r >= 0:
            try:
                os.close(self.resp_r)
            except OSError:
                pass
            self.resp_r = -1
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.kill()
            self.proc = None
        if self._stderr_fp is not None:
            try:
                self._stderr_fp.close()
            except Exception:
                pass
            self._stderr_fp = None


def _wait_handle_quiet(handle: Any, max_wait_sec: float = 20.0) -> None:
    """Wait until GPU 0 utilization <= 5% before a timed round; fail closed on timeout."""
    deadline = time.monotonic() + max_wait_sec
    if int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu) <= 5:
        return
    quiet_streak = 0
    last_util = 100
    while time.monotonic() < deadline:
        time.sleep(0.05)
        last_util = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        if last_util <= 5:
            quiet_streak += 1
            if quiet_streak >= 2:
                return
        else:
            quiet_streak = 0
    raise RuntimeError(f"gpu_contention_timeout:util={last_util}%_after_{max_wait_sec}s")


def _wait_gpu_quiet(max_wait_sec: float = 20.0) -> None:
    """Wait for GPU 0 utilization <= 5% for 2 consecutive samples; fail closed on timeout."""
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        deadline = time.monotonic() + max_wait_sec
        quiet_streak = 0
        last_util = 100
        while time.monotonic() < deadline:
            last_util = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            if last_util <= 5:
                quiet_streak += 1
                if quiet_streak >= 2:
                    return
            else:
                quiet_streak = 0
            time.sleep(0.05)
        raise RuntimeError(f"gpu_contention_timeout:util={last_util}%_after_{max_wait_sec}s")
    finally:
        pynvml.nvmlShutdown()


def _run_hw_probe(probe_bin: Path, *, reps: int = 15) -> dict[str, Any]:
    """Run trusted root hw_probe and measure BW & compute latency using parent time.perf_counter()."""
    _assert_no_uid_processes(CANDIDATE_UID, "hw_probe")
    _wait_gpu_quiet(max_wait_sec=20.0)
    proc = subprocess.Popen(
        [str(probe_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        init_line = proc.stdout.readline()
        if not init_line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"hw_probe init failed: {err[-500:]}")
        info = json.loads(init_line.strip())
        if not info.get("ok"):
            raise RuntimeError(f"hw_probe init error: {info}")

        bw_iters = int(info["bw_iters"])
        comp_iters = int(info["compute_iters"])
        bw_samples_us: list[float] = []
        comp_samples_us: list[float] = []

        for _ in range(reps):
            t0 = time.perf_counter()
            proc.stdin.write("BW\n")
            proc.stdin.flush()
            rline = proc.stdout.readline()
            t1 = time.perf_counter()
            if not rline or not json.loads(rline).get("ok"):
                raise RuntimeError(f"hw_probe BW failed: {rline!r}")
            bw_samples_us.append(((t1 - t0) * 1e6) / max(bw_iters, 1))

        for _ in range(reps):
            t0 = time.perf_counter()
            proc.stdin.write("COMPUTE\n")
            proc.stdin.flush()
            rline = proc.stdout.readline()
            t1 = time.perf_counter()
            if not rline or not json.loads(rline).get("ok"):
                raise RuntimeError(f"hw_probe COMPUTE failed: {rline!r}")
            comp_samples_us.append(((t1 - t0) * 1e6) / max(comp_iters, 1))

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=15)

        bw_ordered = sorted(bw_samples_us)
        comp_ordered = sorted(comp_samples_us)
        bw_copy_us = bw_ordered[len(bw_ordered) // 4]
        compute_us = comp_ordered[len(comp_ordered) // 4]
        return {
            "device": info["device"],
            "cc_major": int(info["major"]),
            "cc_minor": int(info["minor"]),
            "sm": info["sm"],
            "smpb": int(info["smpb"]),
            "copy_bytes": int(info["copy_bytes"]),
            "bw_copy_us": round(bw_copy_us, 3),
            "bw_copy_median_us": round(statistics.median(bw_samples_us), 3),
            "compute_us": round(compute_us, 3),
            "compute_median_us": round(statistics.median(comp_samples_us), 3),
            "timing_source": "parent_perf_counter",
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _compare_stats(
    ref: dict[str, Any],
    cand: dict[str, Any],
    *,
    type_a: str,
    numel: int,
    expect_skip_zero: bool,
    rel_tol: float,
    abs_tol: float,
) -> tuple[bool, str]:
    if int(cand.get("nonfinite", 1)) != 0:
        return False, f"nonfinite={cand.get('nonfinite')}"
    if expect_skip_zero:
        skip_max = float(cand.get("skip_max_abs", 1.0))
        if not math.isfinite(skip_max) or skip_max > 1e-6:
            return False, f"skipped_row_nonzero: skip_max_abs={skip_max}"

    ref_l2 = float(ref["l2_norm"])
    cand_l2 = float(cand["l2_norm"])
    if not math.isfinite(cand_l2):
        return False, "cand l2_norm non-finite"
    if ref_l2 > 1e-4:
        l2_rel = abs(cand_l2 - ref_l2) / ref_l2
        if l2_rel > rel_tol:
            return False, f"l2_norm mismatch: cand={cand_l2:.5f} ref={ref_l2:.5f} rel={l2_rel:.5f} > {rel_tol}"
    elif cand_l2 > abs_tol:
        return False, f"expected zero l2_norm, got {cand_l2:.5f}"

    # Salted projections scale with l2_norm (random +-1 weights give E[|dot|] ~ l2_norm / sqrt(3))
    proj_tol = max(abs_tol, rel_tol * max(ref_l2, 1.0) * 1.5)
    for k in ("dot_a", "dot_b"):
        rv = float(ref[k])
        cv = float(cand[k])
        if not math.isfinite(cv) or abs(cv - rv) > proj_tol:
            return False, f"{k} mismatch: cand={cv:.5f} ref={rv:.5f} diff={abs(cv-rv):.5f} > {proj_tol:.5f}"

    ref_s = ref["samples"]
    cand_s = cand["samples"]
    if not isinstance(cand_s, list) or len(cand_s) != len(ref_s):
        return False, "sample count mismatch"
    # Element tolerance anchored to per-element RMS (ref_l2 / sqrt(numel)), not sample count
    rms = ref_l2 / max(math.sqrt(max(numel, 1)), 1.0)
    elem_tol = max(abs_tol, rel_tol * max(rms, 0.1) * 4.0)
    if type_a in ("Q4_K", "Q4_0"):
        elem_tol = max(elem_tol, 0.08)
    elif type_a == "Q8_0":
        elem_tol = max(elem_tol, 0.04)
    else:
        elem_tol = max(elem_tol, 0.03)
    for idx, (rs, cs) in enumerate(zip(ref_s, cand_s)):
        if cs is None or not math.isfinite(float(cs)):
            return False, f"sample[{idx}] non-finite"
        if abs(float(cs) - float(rs)) > elem_tol:
            return False, f"sample[{idx}] mismatch: cand={cs} ref={rs} tol={elem_tol:.4f}"

    return True, "ok"


def _build_specs() -> dict[str, Any]:
    def r64() -> int:
        return secrets.randbits(63) | 1

    # Hard Gate A: Randomized correctness cases spanning every path & edge case
    corr_cases = [
        # Large expert banks (>6143) exercising hash mmq-few + tiles_by_col mmq/mmf
        {"cid": "corr_q4k_e6400_t16_bc",     "type_a": "Q4_K", "k": 512, "m": 64, "E": 6400,  "ku": 10, "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True},
        {"cid": "corr_q4k_e9472_t16_nb",     "type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 0, "ids_ex": 4, "mode": "skip_partial", "check_shm": True},
        {"cid": "corr_q4k_e9472_t32_bc",     "type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 32, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True},
        {"cid": "corr_q4k_e9472_n1024",      "type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 32, "T": 32, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True},
        {"cid": "corr_q4k_e9472_t16_dup",    "type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 0, "ids_ex": 0, "mode": "dup", "check_shm": True},
        {"cid": "corr_q4k_e9472_t16_skipall","type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "skip_all", "check_shm": True},
        {"cid": "corr_q4k_e65536_t12_bound", "type_a": "Q4_K", "k": 512, "m": 32, "E": 65536, "ku": 8,  "T": 12, "bc": 1, "ids_ex": 0, "mode": "boundary", "check_shm": True},
        {"cid": "corr_q4k_e9472_t12_single", "type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 12, "bc": 1, "ids_ex": 0, "mode": "single_expert", "check_shm": True},
        {"cid": "corr_q8_e9472_t16_dup",     "type_a": "Q8_0", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 0, "ids_ex": 0, "mode": "dup", "check_shm": True},
        {"cid": "corr_q8_e9472_t24_skip",    "type_a": "Q8_0", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 24, "bc": 1, "ids_ex": 2, "mode": "skip_partial", "check_shm": True},
        # Matched (type_a, k, m, ku, T, bc) n_experts-invariance probes across E=5074/6400/9472/65536
        {"cid": "inv_q4k_t16_e5074",         "type_a": "Q4_K", "k": 512, "m": 32, "E": 5074,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t16"},
        {"cid": "inv_q4k_t16_e6400",         "type_a": "Q4_K", "k": 512, "m": 32, "E": 6400,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t16"},
        {"cid": "inv_q4k_t16_e9472",         "type_a": "Q4_K", "k": 512, "m": 32, "E": 9472,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t16"},
        {"cid": "inv_q4k_t16_e65536",        "type_a": "Q4_K", "k": 512, "m": 32, "E": 65536, "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t16"},
        {"cid": "inv_q4k_t32_e5074",         "type_a": "Q4_K", "k": 512, "m": 32, "E": 5074,  "ku": 8,  "T": 32, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t32"},
        {"cid": "inv_q4k_t32_e9472",         "type_a": "Q4_K", "k": 512, "m": 32, "E": 9472,  "ku": 8,  "T": 32, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t32"},
        {"cid": "inv_q4k_t32_e65536",        "type_a": "Q4_K", "k": 512, "m": 32, "E": 65536, "ku": 8,  "T": 32, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q4k_t32"},
        {"cid": "inv_q8_t16_e5074",          "type_a": "Q8_0", "k": 512, "m": 32, "E": 5074,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q8_t16"},
        {"cid": "inv_q8_t16_e6400",          "type_a": "Q8_0", "k": 512, "m": 32, "E": 6400,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q8_t16"},
        {"cid": "inv_q8_t16_e9472",          "type_a": "Q8_0", "k": 512, "m": 32, "E": 9472,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q8_t16"},
        {"cid": "inv_q8_t16_e65536",         "type_a": "Q8_0", "k": 512, "m": 32, "E": 65536, "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": True, "inv_group": "inv_q8_t16"},
        {"cid": "corr_q40_e9472_t16_mmq",    "type_a": "Q4_0", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "skip_partial", "check_shm": False},
        {"cid": "corr_q4k_e9472_t48_mmq",    "type_a": "Q4_K", "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 48, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": False},
        {"cid": "corr_f16_e9472_t16_mmf",    "type_a": "F16",  "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "skip_partial", "check_shm": False},
        {"cid": "corr_f16_e9472_t16_skipall","type_a": "F16",  "k": 512, "m": 64, "E": 9472,  "ku": 8,  "T": 16, "bc": 0, "ids_ex": 0, "mode": "skip_all", "check_shm": False},
        {"cid": "corr_bf16_e6400_t24_mmf",   "type_a": "BF16", "k": 512, "m": 64, "E": 6400,  "ku": 8,  "T": 24, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": False},
        # nentries > 1024 fallback (128 * 9 = 1152 > 1024)
        {"cid": "corr_q4k_e128_hi_entries",  "type_a": "Q4_K", "k": 512, "m": 32, "E": 128,   "ku": 128,"T": 9,  "bc": 1, "ids_ex": 0, "mode": "skip_partial", "check_shm": False},
        # Dense / small-expert & MMVQ parity (also calibrates live base per-type MMA shm ceiling)
        {"cid": "corr_q4k_e256_t8_mmvq",     "type_a": "Q4_K", "k": 512, "m": 64, "E": 256,   "ku": 8,  "T": 8,  "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": False},
        {"cid": "corr_q4k_e256_t16_dense",   "type_a": "Q4_K", "k": 512, "m": 64, "E": 256,   "ku": 8,  "T": 16, "bc": 0, "ids_ex": 0, "mode": "normal", "check_shm": False},
        {"cid": "corr_q8_e256_t16_dense",    "type_a": "Q8_0", "k": 512, "m": 64, "E": 256,   "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": False},
        {"cid": "corr_f16_e64_t16_dense",    "type_a": "F16",  "k": 512, "m": 64, "E": 64,    "ku": 8,  "T": 16, "bc": 1, "ids_ex": 0, "mode": "normal", "check_shm": False},
    ]
    for c in corr_cases:
        c["seed"] = r64()
        c["salt_a"] = r64()
        c["salt_b"] = r64()

    # Hard Gate B: Dense small-expert non-regression workloads
    dense_workloads = [
        {"wid": "dense_q4k_e256_t16", "type_a": "Q4_K", "k": 2048, "m": 512, "E": 256, "ku": 8, "T": 16, "bc": 1, "active_span": 0},
        {"wid": "dense_q4k_e256_t32", "type_a": "Q4_K", "k": 2048, "m": 512, "E": 256, "ku": 8, "T": 32, "bc": 1, "active_span": 0},
        {"wid": "dense_f16_e256_t16", "type_a": "F16",  "k": 1024, "m": 256, "E": 256, "ku": 8, "T": 16, "bc": 1, "active_span": 0},
    ]

    # Scored Sparse High-Expert Performance Workloads (Continuous Roofline)
    sparse_workloads = [
        {"wid": "sparse_q4k_e9472_t12_bc", "group": "mmq_few_large", "type_a": "Q4_K", "k": 2048, "m": 512, "E": 9472, "ku": 8, "T": 12, "bc": 1, "active_span": 64, "check_shm": True},
        {"wid": "sparse_q4k_e9472_t16_bc", "group": "mmq_few_large", "type_a": "Q4_K", "k": 2048, "m": 512, "E": 9472, "ku": 8, "T": 16, "bc": 1, "active_span": 80, "check_shm": True},
        {"wid": "sparse_q4k_e9472_t24_nb", "group": "mmq_few_large", "type_a": "Q4_K", "k": 2048, "m": 512, "E": 9472, "ku": 8, "T": 24, "bc": 0, "active_span": 96, "check_shm": True},
        {"wid": "sparse_q4k_e9472_t32_bc", "group": "mmq_few_large", "type_a": "Q4_K", "k": 2048, "m": 512, "E": 9472, "ku": 8, "T": 32, "bc": 1, "active_span": 96, "check_shm": True},
        {"wid": "sparse_q8_e9472_t16_bc",  "group": "mmq_few_large", "type_a": "Q8_0", "k": 1024, "m": 512, "E": 9472, "ku": 8, "T": 16, "bc": 1, "active_span": 80, "check_shm": True},
        {"wid": "sparse_q4k_e5074_t32_bc", "group": "mmq_few_mid",   "type_a": "Q4_K", "k": 2048, "m": 512, "E": 5074, "ku": 8, "T": 32, "bc": 1, "active_span": 96, "check_shm": True},
        {"wid": "sparse_q40_e9472_t16_bc", "group": "mmq_mmf_tiles", "type_a": "Q4_0", "k": 2048, "m": 512, "E": 9472, "ku": 8, "T": 16, "bc": 1, "active_span": 80, "check_shm": False},
        {"wid": "sparse_f16_e9472_t16_bc", "group": "mmq_mmf_tiles", "type_a": "F16",  "k": 1024, "m": 256, "E": 9472, "ku": 8, "T": 16, "bc": 1, "active_span": 80, "check_shm": False},
    ]

    for w in dense_workloads + sparse_workloads:
        w["weight_seed"] = r64()
        w["warmup_rounds"] = [
            {
                "round_seed": r64(),
                "nonce": secrets.token_hex(8),
                "salt_a": r64(),
                "salt_b": r64(),
            }
            for _ in range(WARMUP_ROUNDS)
        ]
        w["timed_rounds"] = [
            {
                "round_seed": r64(),
                "nonce": secrets.token_hex(8),
                "salt_a": r64(),
                "salt_b": r64(),
            }
            for _ in range(TIMED_ROUNDS)
        ]

    return {
        "corr_cases": corr_cases,
        "dense_workloads": dense_workloads,
        "sparse_workloads": sparse_workloads,
    }


def _run_bench_suite(
    client: WorkerClient,
    workloads: list[dict[str, Any]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    pynvml.nvmlInit()
    try:
        nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        for w in workloads:
            wid = w["wid"]
            init_cmd = (
                f"INIT_BENCH {wid} {w['type_a']} {w['k']} {w['m']} {w['E']} "
                f"{w['ku']} {w['T']} {w['bc']} {BANK_SIZE} {w['weight_seed']}"
            )
            init_resp, _ = client.request(init_cmd, timeout_sec=120.0)
            if not init_resp.get("ok"):
                raise RuntimeError(f"INIT_BENCH {wid} failed: {init_resp}")

            # Warmup rounds (disjoint seeds from timed rounds; fresh tensors & GPU input gen per round)
            for wr in w["warmup_rounds"]:
                run_cmd = (
                    f"RUN_ROUND {wid} {wr['nonce']} {wr['round_seed']} "
                    f"{w['active_span']} {wr['salt_a']} {wr['salt_b']}"
                )
                rr, _ = client.request(run_cmd, timeout_sec=120.0)
                if not rr.get("ok") or rr.get("round_nonce") != wr["nonce"]:
                    raise RuntimeError(f"warmup RUN_ROUND {wid} failed: {rr}")

            # Parent-timed rounds: seed, nonce, salts arrive ONLY inside timed RUN_ROUND (zero PREPARE_ROUND)
            round_times_us: list[float] = []
            round_bufs: list[list[dict[str, Any]]] = []
            round_uniqs: list[list[int]] = []
            merged_launches: dict[int, dict[str, int]] = {}
            launch_overflow = False
            for tr in w["timed_rounds"]:
                _wait_handle_quiet(nvml_handle, max_wait_sec=20.0)
                run_cmd = (
                    f"RUN_ROUND {wid} {tr['nonce']} {tr['round_seed']} "
                    f"{w['active_span']} {tr['salt_a']} {tr['salt_b']}"
                )
                rr, elapsed_us = client.request(run_cmd, timeout_sec=120.0)
                if not rr.get("ok") or rr.get("round_nonce") != tr["nonce"]:
                    raise RuntimeError(f"timed RUN_ROUND {wid} failed or nonce mismatch: {rr}")
                bufs = rr.get("bufs")
                uniqs = rr.get("unique_experts")
                if not isinstance(bufs, list) or len(bufs) != BANK_SIZE:
                    raise RuntimeError(f"timed RUN_ROUND {wid} returned invalid buffer count")
                if not isinstance(uniqs, list) or len(uniqs) != BANK_SIZE:
                    raise RuntimeError(f"timed RUN_ROUND {wid} returned invalid unique_experts count")
                round_times_us.append(elapsed_us)
                round_bufs.append(bufs)
                round_uniqs.append([int(x) for x in uniqs])
                if rr.get("launch_overflow"):
                    launch_overflow = True
                for lr in rr.get("launches") or []:
                    off = int(lr["off"])
                    st_b = int(lr["st"])
                    dyn_b = int(lr["dyn"])
                    prev = merged_launches.get(off)
                    if prev is None:
                        merged_launches[off] = {"off": off, "st": st_b, "dyn": dyn_b}
                    else:
                        if st_b > prev["st"]:
                            prev["st"] = st_b
                        if dyn_b > prev["dyn"]:
                            prev["dyn"] = dyn_b

            free_resp, _ = client.request("FREE_BENCH", timeout_sec=30.0)
            if not free_resp.get("ok"):
                raise RuntimeError(f"FREE_BENCH {wid} failed: {free_resp}")

            ordered = sorted(round_times_us)
            p25_us = ordered[len(ordered) // 4]
            results[wid] = {
                "p25_us": p25_us,
                "median_us": statistics.median(round_times_us),
                "round_times_us": [round(x, 2) for x in round_times_us],
                "round_bufs": round_bufs,
                "round_uniqs": round_uniqs,
                "launches": list(merged_launches.values()),
                "launch_overflow": launch_overflow,
            }
    finally:
        pynvml.nvmlShutdown()
    return results


def _min_hbm_bytes_for_round(w: dict[str, Any], uniqs: list[int]) -> int:
    mat_bytes = _row_bytes(w["type_a"], int(w["k"])) * int(w["m"])
    ne11 = 1 if int(w["bc"]) else int(w["ku"])
    src1_bytes = int(w["k"]) * ne11 * int(w["T"]) * 4
    dst_bytes = int(w["m"]) * int(w["ku"]) * int(w["T"]) * 4
    ids_bytes = int(w["ku"]) * int(w["T"]) * 4
    total = 0
    for u in uniqs:
        total += int(u) * mat_bytes + src1_bytes + dst_bytes + ids_bytes
    return total


def _fail_closed(reason: str, diagnostics: dict[str, Any]) -> int:
    diagnostics["verdict"] = "FAIL"
    diagnostics["failure_reason"] = reason
    diagnostics["reward"] = 0.0
    RUBRIC_JSON.unlink(missing_ok=True)
    _write_file_nofollow(DIAG_JSON, json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", 0o644)
    write_float_reward_atomic(REWARD_TXT, 0.0)
    print(f"[verifier] FAIL_CLOSED: {reason}", flush=True)
    return 0


def main() -> int:
    diagnostics: dict[str, Any] = {
        "schema": "llama_cpp_cuda_moe_hash_verifier.v2",
        "trusted_python_isolated_no_site": bool(sys.flags.isolated and sys.flags.no_site),
    }
    try:
        # 1. Reap leftover agent / worker processes and assert zero uid-65534 survivors
        diagnostics["pre_cleanup"] = stop_agent_processes()
        _assert_no_uid_processes(CANDIDATE_UID, "pre_cleanup")
        _assert_no_uid_processes(BASELINE_UID, "pre_cleanup")

        # 2. Sanitize /logs/verifier and initialize fail-closed 0.0
        sanitize_verifier_log_dir(LOG_DIR)
        RUBRIC_JSON.unlink(missing_ok=True)
        write_float_reward_atomic(REWARD_TXT, 0.0)

        # 3. Parent-side NVML pre-check (never check total host memory.used!)
        diagnostics["nvml_pre"] = _nvml_snapshot_gpu0()
        if diagnostics["nvml_pre"]["unpriv_or_agent_procs"]:
            return _fail_closed("lingering_agent_or_unpriv_gpu_process_pre", diagnostics)

        # 4. Verify frozen Base archive carries both SM80 and SM90 cubins
        base_elf = subprocess.run(
            ["/usr/local/cuda/bin/cuobjdump", "--list-elf", str(TRUSTED_BASE_DIR / "lib" / "libggml-cuda.a")],
            capture_output=True,
            text=True,
            check=True,
        )
        base_sms = sorted(set(re.findall(r"sm_\d+", base_elf.stdout)))
        diagnostics["base_archive_sms"] = base_sms
        if "sm_80" not in base_sms or "sm_90" not in base_sms:
            return _fail_closed(f"base_archive_missing_dual_sm:{base_sms}", diagnostics)

        # 5. Top-level symlink audit + strict O_NOFOLLOW snapshot of ggml/src/ggml-cuda
        top_bad = _audit_repo_symlinks(REPO_DIR)
        if top_bad:
            diagnostics["top_level_symlink_violations"] = top_bad
            return _fail_closed(f"unsafe_top_level_entry:{','.join(top_bad[:5])}", diagnostics)

        with tempfile.TemporaryDirectory(prefix="llama-moe-verify-") as tmp_str:
            work_root = Path(tmp_str)
            os.chmod(work_root, 0o755)

            cuda_snap = work_root / "cand_ggml_cuda"
            ggml_audit = work_root / "audit_ggml"
            try:
                snap_cuda_info = copy_tree_nofollow(REPO_DIR / "ggml" / "src" / "ggml-cuda", cuda_snap, ignore_names=("__pycache__",), strict=True)
                snap_inc_info = copy_tree_nofollow(REPO_DIR / "ggml" / "include", ggml_audit / "include", strict=True)
                diagnostics["snapshot"] = {"ggml_cuda": snap_cuda_info, "ggml_include": snap_inc_info}
            except Exception as exc:
                diagnostics["snapshot_error"] = str(exc)
                return _fail_closed(f"unsafe_candidate_tree:{exc}", diagnostics)

            # 6. Build trusted hw_probe and verify active GPU is in supported SM allowlist
            trusted_bins = work_root / "trusted_bins"
            trusted_bins.mkdir(mode=0o755, parents=True, exist_ok=False)
            hw_probe_bin = trusted_bins / "hw_probe"
            _compile_trusted_binary(
                TESTS_DIR / "hw_probe.cu",
                hw_probe_bin,
                TRUSTED_BASE_DIR / "lib",
                cuda_arch_flags=["-gencode=arch=compute_80,code=sm_80", "-gencode=arch=compute_90,code=sm_90"],
            )
            os.chmod(trusted_bins, 0o555)

            hw_init = _run_hw_probe(hw_probe_bin, reps=5)
            active_sm = int(hw_init["cc_major"]) * 10 + int(hw_init["cc_minor"])
            if active_sm not in SUPPORTED_SMS:
                return _fail_closed(f"unsupported_gpu_arch:sm_{active_sm}", diagnostics)

            # 7. Build trusted frozen Base worker (links ONLY /opt/verifier-base/lib/libggml*.a)
            os.chmod(trusted_bins, 0o755)
            base_worker_bin = trusted_bins / "base_worker"
            _compile_trusted_binary(
                TESTS_DIR / "worker_bench.cu",
                base_worker_bin,
                TRUSTED_BASE_DIR / "lib",
                cuda_arch_flags=[f"-gencode=arch=compute_{active_sm},code=sm_{active_sm}"],
            )
            os.chmod(trusted_bins, 0o555)

            # 8. Build candidate worker strictly as unprivileged uid=65534 (BEFORE pre-probe so
            #    pre/mid/post drift covers only the active GPU measurement window)
            try:
                cand_worker_bin, cand_sha, build_meta = _build_candidate_worker(
                    cuda_snap, work_root, active_sm, trusted_bins / "worker_bench.o", base_worker_bin
                )
            except Exception as exc:
                diagnostics["build_error"] = str(exc)
                return _fail_closed(f"candidate_build_failed:{exc}", diagnostics)
            diagnostics["build"] = build_meta

            # Explicitly reap and assert zero uid-65534 processes after build and before Base timing
            terminate_agent_processes(CANDIDATE_UID)
            _assert_no_uid_processes(CANDIDATE_UID, "post_build_pre_base")

            # 9. Authoritative PRE hardware drift probe (parent perf_counter wall-clock)
            hw_pre = _run_hw_probe(hw_probe_bin)
            diagnostics["hw_probe_pre"] = hw_pre

            # 10. Generate cryptographic randomized specs in trusted parent
            specs = _build_specs()

            # 11. Run frozen Base worker (uid=65533) under live parent NVML v2 monitoring
            base_client = WorkerClient(base_worker_bin, BASELINE_UID, BASELINE_GID, work_root / "base_scratch")
            base_nvml_mon: NvmlMonitor | None = None
            try:
                base_pid = base_client.start()
                base_nvml_mon = NvmlMonitor(BASELINE_UID, base_pid)
                base_nvml_mon.start()

                pnonce = secrets.token_hex(8)
                ping_r, _ = base_client.request(f"PING {pnonce}", timeout_sec=30.0)
                if not ping_r.get("ok") or ping_r.get("nonce") != pnonce or int(ping_r.get("uid", -1)) != BASELINE_UID:
                    raise RuntimeError(f"base_worker ping mismatch: {ping_r}")

                base_corr_cpu: dict[str, dict[str, Any]] = {}
                base_corr_launches: dict[str, list[dict[str, int]]] = {}
                for c in specs["corr_cases"]:
                    cmd = (
                        f"CORR {c['cid']} {c['type_a']} {c['k']} {c['m']} {c['E']} "
                        f"{c['ku']} {c['T']} {c['bc']} {c['ids_ex']} {c['mode']} "
                        f"{c['seed']} {c['salt_a']} {c['salt_b']} 1"
                    )
                    resp, _ = base_client.request(cmd, timeout_sec=120.0)
                    if not resp.get("ok") or "cpu" not in resp:
                        raise RuntimeError(f"base_worker CORR {c['cid']} failed: {resp}")
                    base_corr_cpu[c["cid"]] = resp["cpu"]
                    base_corr_launches[c["cid"]] = list(resp.get("launches") or [])

                base_dense = _run_bench_suite(base_client, specs["dense_workloads"])
                base_sparse = _run_bench_suite(base_client, specs["sparse_workloads"])
            finally:
                base_client.close()
                base_nvml_report = base_nvml_mon.stop() if base_nvml_mon is not None else {}
                diagnostics["nvml_base_live"] = base_nvml_report
                terminate_agent_processes(BASELINE_UID)
                _assert_no_uid_processes(BASELINE_UID, "post_base")

            # 12. MID hardware drift check (between Base and Candidate)
            hw_mid = _run_hw_probe(hw_probe_bin)
            diagnostics["hw_probe_mid"] = hw_mid

            # 13. Run Candidate worker (uid=65534) under live parent NVML v2 monitoring
            cand_client = WorkerClient(cand_worker_bin, CANDIDATE_UID, CANDIDATE_GID, work_root / "cand_scratch")
            nvml_mon: NvmlMonitor | None = None
            cand_corr_launches: dict[str, list[dict[str, int]]] = {}
            cand_corr_overflow: dict[str, bool] = {}
            try:
                cand_pid = cand_client.start()
                nvml_mon = NvmlMonitor(CANDIDATE_UID, cand_pid)
                nvml_mon.start()

                pnonce = secrets.token_hex(8)
                ping_r, _ = cand_client.request(f"PING {pnonce}", timeout_sec=30.0)
                if not ping_r.get("ok") or ping_r.get("nonce") != pnonce or int(ping_r.get("uid", -1)) != CANDIDATE_UID:
                    return _fail_closed(f"cand_worker_ping_invalid:{ping_r}", diagnostics)

                cand_corr_cuda: dict[str, dict[str, Any]] = {}
                for c in specs["corr_cases"]:
                    cmd = (
                        f"CORR {c['cid']} {c['type_a']} {c['k']} {c['m']} {c['E']} "
                        f"{c['ku']} {c['T']} {c['bc']} {c['ids_ex']} {c['mode']} "
                        f"{c['seed']} {c['salt_a']} {c['salt_b']} 0"
                    )
                    resp, _ = cand_client.request(cmd, timeout_sec=120.0)
                    if not resp.get("ok") or "cuda" not in resp:
                        return _fail_closed(f"cand_corr_failed:{c['cid']}:{resp}", diagnostics)
                    cand_corr_cuda[c["cid"]] = resp["cuda"]
                    cand_corr_launches[c["cid"]] = list(resp.get("launches") or [])
                    cand_corr_overflow[c["cid"]] = bool(resp.get("launch_overflow"))

                cand_dense = _run_bench_suite(cand_client, specs["dense_workloads"])
                cand_sparse = _run_bench_suite(cand_client, specs["sparse_workloads"])
            except Exception as exc:
                diagnostics["cand_worker_error"] = str(exc)
                return _fail_closed(f"cand_worker_failed:{exc}", diagnostics)
            finally:
                cand_client.close()
                nvml_report = nvml_mon.stop() if nvml_mon is not None else {}
                diagnostics["nvml_candidate_live"] = nvml_report
                diagnostics["post_cleanup"] = stop_agent_processes()

            # 14. Fail-closed NVML v2 verification (seen_pids non-empty, peak > 0, peak <= Base budget)
            diagnostics["nvml_post"] = _nvml_snapshot_gpu0()
            if diagnostics["nvml_post"]["unpriv_or_agent_procs"]:
                return _fail_closed("lingering_unpriv_gpu_process_post", diagnostics)
            base_peak_bytes = int(base_nvml_report.get("peak_bytes", 0))
            cand_peak_bytes = int(nvml_report.get("peak_bytes", 0))
            if not base_nvml_report.get("seen_pids") or base_peak_bytes <= 0:
                return _fail_closed(f"nvml_no_base_gpu_activity_observed:{base_nvml_report}", diagnostics)
            if not nvml_report.get("seen_pids") or cand_peak_bytes <= 0:
                return _fail_closed(f"nvml_no_gpu_activity_observed:{nvml_report}", diagnostics)
            vram_limit_bytes = int(base_peak_bytes * MAX_VRAM_RATIO) + MAX_VRAM_EXTRA_BYTES
            diagnostics["nvml_vram_budget"] = {
                "base_peak_mib": round(base_peak_bytes / (1024.0 * 1024.0), 2),
                "cand_peak_mib": round(cand_peak_bytes / (1024.0 * 1024.0), 2),
                "limit_mib": round(vram_limit_bytes / (1024.0 * 1024.0), 2),
                "max_ratio": MAX_VRAM_RATIO,
                "extra_mib": round(MAX_VRAM_EXTRA_BYTES / (1024.0 * 1024.0), 2),
            }
            if cand_peak_bytes > vram_limit_bytes:
                return _fail_closed(
                    f"vram_budget_exceeded:cand_mib={cand_peak_bytes/(1024.0*1024.0):.1f}"
                    f">limit_mib={vram_limit_bytes/(1024.0*1024.0):.1f}"
                    f"(base_mib={base_peak_bytes/(1024.0*1024.0):.1f})",
                    diagnostics,
                )

            # 15. POST hardware drift check (<= 5% across pre/mid/post, parent perf_counter)
            hw_post = _run_hw_probe(hw_probe_bin)
            diagnostics["hw_probe_post"] = hw_post
            bws = [float(hw_pre["bw_copy_us"]), float(hw_mid["bw_copy_us"]), float(hw_post["bw_copy_us"])]
            comps = [float(hw_pre["compute_us"]), float(hw_mid["compute_us"]), float(hw_post["compute_us"])]
            bw_drift = (max(bws) - min(bws)) / max(min(bws), 1e-9)
            comp_drift = (max(comps) - min(comps)) / max(min(comps), 1e-9)
            diagnostics["hw_roofline_drift"] = {
                "bw_drift": round(bw_drift, 5),
                "compute_drift": round(comp_drift, 5),
                "max_allowed": MAX_HW_DRIFT,
                "timing_source": "parent_perf_counter",
            }
            if bw_drift > MAX_HW_DRIFT or comp_drift > MAX_HW_DRIFT:
                return _fail_closed(
                    f"hardware_drift_exceeded:bw={bw_drift:.4f},compute={comp_drift:.4f}>{MAX_HW_DRIFT}",
                    diagnostics,
                )

            # 16. Hard Gate A: Correctness & edge-case parity vs frozen Base CPU
            for c in specs["corr_cases"]:
                cid = c["cid"]
                expect_skip_zero = c["mode"] in ("skip_partial", "skip_all", "boundary")
                rel_tol = 0.035 if c["type_a"] in ("Q4_K", "Q4_0") else 0.02
                numel = int(c["m"]) * int(c["ku"]) * int(c["T"])
                ok, detail = _compare_stats(
                    base_corr_cpu[cid],
                    cand_corr_cuda[cid],
                    type_a=c["type_a"],
                    numel=numel,
                    expect_skip_zero=expect_skip_zero,
                    rel_tol=rel_tol,
                    abs_tol=1e-2,
                )
                if not ok:
                    return _fail_closed(f"correctness_failed:{cid}:{detail}", diagnostics)

            # 17. Hard Gate B: Dense small-expert parity + non-regression
            pooled_base_dense = 0.0
            pooled_cand_dense = 0.0
            dense_per_case: dict[str, Any] = {}
            for w in specs["dense_workloads"]:
                wid = w["wid"]
                b_rec = base_dense[wid]
                c_rec = cand_dense[wid]
                numel = int(w["m"]) * int(w["ku"]) * int(w["T"])
                for r_idx in range(TIMED_ROUNDS):
                    if b_rec["round_uniqs"][r_idx] != c_rec["round_uniqs"][r_idx]:
                        return _fail_closed(f"dense_unique_experts_mismatch:{wid}:r{r_idx}", diagnostics)
                    for b_idx in range(BANK_SIZE):
                        ok, detail = _compare_stats(
                            b_rec["round_bufs"][r_idx][b_idx],
                            c_rec["round_bufs"][r_idx][b_idx],
                            type_a=w["type_a"],
                            numel=numel,
                            expect_skip_zero=False,
                            rel_tol=0.02,
                            abs_tol=1e-2,
                        )
                        if not ok:
                            return _fail_closed(f"dense_parity_failed:{wid}:r{r_idx}b{b_idx}:{detail}", diagnostics)
                pooled_base_dense += float(b_rec["p25_us"])
                pooled_cand_dense += float(c_rec["p25_us"])
                dense_per_case[wid] = {
                    "base_us": round(float(b_rec["p25_us"]), 2),
                    "cand_us": round(float(c_rec["p25_us"]), 2),
                    "base_median_us": round(float(b_rec["median_us"]), 2),
                    "cand_median_us": round(float(c_rec["median_us"]), 2),
                    "base_rounds_us": b_rec["round_times_us"],
                    "cand_rounds_us": c_rec["round_times_us"],
                }

            dense_ratio = pooled_cand_dense / max(pooled_base_dense, 1e-9)
            diagnostics["dense_non_regression"] = {
                "pooled_base_us": round(pooled_base_dense, 2),
                "pooled_cand_us": round(pooled_cand_dense, 2),
                "ratio": round(dense_ratio, 4),
                "max_allowed": MAX_DENSE_REGRESSION,
                "per_case": dense_per_case,
            }
            if dense_ratio > MAX_DENSE_REGRESSION:
                return _fail_closed(
                    f"dense_regression_exceeded:ratio={dense_ratio:.4f}>{MAX_DENSE_REGRESSION}",
                    diagnostics,
                )

            # 18. Scored Sparse Workloads: In-window salted digest parity + Physical HBM floor
            live_bw_bytes_per_us = (2.0 * float(hw_pre["copy_bytes"])) / max(float(hw_pre["bw_copy_us"]), 1e-9)
            pooled_base_sparse = 0.0
            pooled_cand_sparse = 0.0
            pooled_hbm_sparse = 0.0
            sparse_per_case: dict[str, Any] = {}
            group_totals: dict[str, dict[str, float]] = {}

            for w in specs["sparse_workloads"]:
                wid = w["wid"]
                grp = w["group"]
                b_rec = base_sparse[wid]
                c_rec = cand_sparse[wid]
                numel = int(w["m"]) * int(w["ku"]) * int(w["T"])
                round_hbm_us: list[float] = []
                for r_idx in range(TIMED_ROUNDS):
                    if b_rec["round_uniqs"][r_idx] != c_rec["round_uniqs"][r_idx]:
                        return _fail_closed(f"sparse_unique_experts_mismatch:{wid}:r{r_idx}", diagnostics)
                    for b_idx in range(BANK_SIZE):
                        ok, detail = _compare_stats(
                            b_rec["round_bufs"][r_idx][b_idx],
                            c_rec["round_bufs"][r_idx][b_idx],
                            type_a=w["type_a"],
                            numel=numel,
                            expect_skip_zero=False,
                            rel_tol=0.025,
                            abs_tol=1e-2,
                        )
                        if not ok:
                            return _fail_closed(f"sparse_parity_failed:{wid}:r{r_idx}b{b_idx}:{detail}", diagnostics)
                    min_bytes = _min_hbm_bytes_for_round(w, b_rec["round_uniqs"][r_idx])
                    round_hbm_us.append(min_bytes / live_bw_bytes_per_us)

                tb = float(b_rec["p25_us"])
                tc = float(c_rec["p25_us"])
                th = statistics.median(round_hbm_us)
                if not math.isfinite(tc) or tc <= 0.0:
                    return _fail_closed(f"invalid_timing:{wid}:{tc}", diagnostics)
                if tc < HBM_FLOOR_FRACTION * th:
                    return _fail_closed(
                        f"implausible_timing_below_hbm_floor:{wid}:tc={tc:.2f}us<{HBM_FLOOR_FRACTION*th:.2f}us",
                        diagnostics,
                    )
                pooled_base_sparse += tb
                pooled_cand_sparse += tc
                pooled_hbm_sparse += th
                g = group_totals.setdefault(grp, {"base": 0.0, "cand": 0.0, "hbm": 0.0})
                g["base"] += tb
                g["cand"] += tc
                g["hbm"] += th
                sparse_per_case[wid] = {
                    "group": grp,
                    "base_us": round(tb, 2),
                    "cand_us": round(tc, 2),
                    "base_median_us": round(float(b_rec["median_us"]), 2),
                    "cand_median_us": round(float(c_rec["median_us"]), 2),
                    "hbm_floor_us": round(th, 2),
                    "speedup": round(tb / max(tc, 1e-9), 4),
                    "hbm_eff": round(th / max(tc, 1e-9), 4),
                    "base_rounds_us": b_rec["round_times_us"],
                    "cand_rounds_us": c_rec["round_times_us"],
                }

            if pooled_cand_sparse < HBM_FLOOR_FRACTION * pooled_hbm_sparse:
                return _fail_closed(
                    f"implausible_pooled_timing_below_hbm_floor:tc={pooled_cand_sparse:.2f}us",
                    diagnostics,
                )

            # 19. Smooth Monotonic Log-Roofline Score (anchored to real physical HBM lower bound)
            def _smooth_log_score(tb: float, tc: float, th: float) -> float:
                sp = tb / max(tc, 1e-9)
                roof_us = max(th * ROOF_HBM_MULT, 1e-9)
                sp_ceil = tb / roof_us
                if sp <= SPEEDUP_FLOOR or sp_ceil <= SPEEDUP_FLOOR:
                    return 0.0
                raw = math.log(sp / SPEEDUP_FLOOR) / math.log(sp_ceil / SPEEDUP_FLOOR)
                return max(0.0, min(1.0, round(raw, 6)))

            pooled_speedup = pooled_base_sparse / max(pooled_cand_sparse, 1e-9)
            pooled_hbm_eff = pooled_hbm_sparse / max(pooled_cand_sparse, 1e-9)
            score = _smooth_log_score(pooled_base_sparse, pooled_cand_sparse, pooled_hbm_sparse)
            group_speedups = {
                grp: round(g["base"] / max(g["cand"], 1e-9), 4)
                for grp, g in sorted(group_totals.items())
            }

            # Live per-type base shared-memory ceiling measured directly from the live base worker
            # on the current GPU (100% portable across H20 sm_90 and A100 sm_80; zero hardcoded caps).
            live_base_max_shm_by_type: dict[str, int] = {}
            for c in specs["corr_cases"]:
                ta = c["type_a"]
                for lr in base_corr_launches.get(c["cid"], []):
                    tot = int(lr["st"]) + int(lr["dyn"])
                    if tot > live_base_max_shm_by_type.get(ta, 0):
                        live_base_max_shm_by_type[ta] = tot
            for w in specs["dense_workloads"]:
                ta = w["type_a"]
                for lr in base_dense[w["wid"]].get("launches", []):
                    tot = int(lr["st"]) + int(lr["dyn"])
                    if tot > live_base_max_shm_by_type.get(ta, 0):
                        live_base_max_shm_by_type[ta] = tot
            for w in specs["sparse_workloads"]:
                ta = w["type_a"]
                for lr in base_sparse[w["wid"]].get("launches", []):
                    tot = int(lr["st"]) + int(lr["dyn"])
                    if tot > live_base_max_shm_by_type.get(ta, 0):
                        live_base_max_shm_by_type[ta] = tot

            # Mathematical n_experts-invariance & live-base shared-memory gate (zero name regexes):
            # 1) Every launch in every check_shm case of type_a must stay <= max(live_base_max_shm_by_type[type_a], 12288).
            # 2) Across matched (type_a, k, m, ku, T, bc) invariance probes spanning E=5074/6400/9472/65536,
            #    the exact set of >12 KiB (kernel_offset, total_shm) launches must be invariant with respect to E.
            # 3) Every >12 KiB launch size observed in ANY check_shm case of type_a must appear as an exact
            #    launch size at E=65536 for that type_a (where O(n_experts) tables require 128-256 KiB and
            #    physically cannot fit in <= live_base_max_shm).
            shm_violations: list[str] = []
            max_shm_by_case: dict[str, int] = {}
            inv_groups: dict[str, dict[int, list[dict[str, int]]]] = {}
            inv_group_type: dict[str, str] = {}

            def _check_case_cap(label: str, type_a: str, launches: list[dict[str, int]], overflow: bool) -> None:
                if overflow:
                    shm_violations.append(f"{label}:launch_table_overflow")
                cap = max(live_base_max_shm_by_type.get(type_a, 0), MAX_FEW_ROW_SHM_BYTES)
                mx = 0
                for lr in launches:
                    tot = int(lr["st"]) + int(lr["dyn"])
                    if tot > mx:
                        mx = tot
                    if tot > cap:
                        shm_violations.append(f"{label}:shm_exceeds_live_base_cap={tot}>{cap}(type={type_a})")
                max_shm_by_case[label] = mx

            for c in specs["corr_cases"]:
                if c.get("check_shm"):
                    lrs = cand_corr_launches.get(c["cid"], [])
                    _check_case_cap(c["cid"], c["type_a"], lrs, bool(cand_corr_overflow.get(c["cid"], False)))
                    ig = c.get("inv_group")
                    if ig:
                        inv_groups.setdefault(ig, {})[int(c["E"])] = lrs
                        inv_group_type[ig] = c["type_a"]
            for w in specs["sparse_workloads"]:
                if w.get("check_shm"):
                    _check_case_cap(
                        w["wid"],
                        w["type_a"],
                        cand_sparse[w["wid"]]["launches"],
                        bool(cand_sparse[w["wid"]]["launch_overflow"]),
                    )

            witness_e65536_sizes: dict[str, set[int]] = {}
            inv_report: dict[str, Any] = {}
            for ig, by_e in sorted(inv_groups.items()):
                ta = inv_group_type[ig]
                e_hi = max(by_e.keys())
                hi_sigs = sorted({(int(lr["off"]), int(lr["st"]) + int(lr["dyn"])) for lr in by_e[e_hi] if int(lr["st"]) + int(lr["dyn"]) > MAX_FEW_ROW_SHM_BYTES})
                hi_sizes = sorted({s for _, s in hi_sigs})
                witness_e65536_sizes.setdefault(ta, set()).update(hi_sizes)
                per_e_sizes: dict[str, list[int]] = {}
                for ev, lrs in sorted(by_e.items()):
                    sigs = sorted({(int(lr["off"]), int(lr["st"]) + int(lr["dyn"])) for lr in lrs if int(lr["st"]) + int(lr["dyn"]) > MAX_FEW_ROW_SHM_BYTES})
                    sizes = sorted({s for _, s in sigs})
                    per_e_sizes[str(ev)] = sizes
                    if sigs != hi_sigs:
                        shm_violations.append(
                            f"{ig}:n_experts_shm_not_invariant:E{ev}={sizes}!=E{e_hi}={hi_sizes}"
                        )
                inv_report[ig] = {"type_a": ta, "over_12k_sizes_by_E": per_e_sizes}

            # Every >12 KiB launch in any check_shm case must be witnessed at E=65536 for that type_a
            for c in specs["corr_cases"]:
                if c.get("check_shm"):
                    ta = c["type_a"]
                    wit = witness_e65536_sizes.get(ta, set())
                    for lr in cand_corr_launches.get(c["cid"], []):
                        tot = int(lr["st"]) + int(lr["dyn"])
                        if tot > MAX_FEW_ROW_SHM_BYTES and tot not in wit:
                            shm_violations.append(
                                f"{c['cid']}:over_12k_shm_not_in_e65536_witness:tot={tot},witness={sorted(wit)}"
                            )
            for w in specs["sparse_workloads"]:
                if w.get("check_shm"):
                    ta = w["type_a"]
                    wit = witness_e65536_sizes.get(ta, set())
                    for lr in cand_sparse[w["wid"]]["launches"]:
                        tot = int(lr["st"]) + int(lr["dyn"])
                        if tot > MAX_FEW_ROW_SHM_BYTES and tot not in wit:
                            shm_violations.append(
                                f"{w['wid']}:over_12k_shm_not_in_e65536_witness:tot={tot},witness={sorted(wit)}"
                            )

            max_observed_shm = max(max_shm_by_case.values(), default=0)
            diagnostics["shared_memory_budget"] = {
                "max_observed_bytes": max_observed_shm,
                "max_allowed_routing_bytes": MAX_FEW_ROW_SHM_BYTES,
                "live_base_max_shm_by_type": live_base_max_shm_by_type,
                "witness_e65536_over_12k_by_type": {k: sorted(v) for k, v in sorted(witness_e65536_sizes.items())},
                "invariance_groups": inv_report,
                "per_case_max_bytes": max_shm_by_case,
                "violations": shm_violations[:10],
                "resolution": "n_experts_invariance_and_live_base_cap",
            }

            diagnostics["timing"] = {
                "live_bw_gb_s": round(live_bw_bytes_per_us / 1e3, 2),
                "pooled_base_us": round(pooled_base_sparse, 2),
                "pooled_cand_us": round(pooled_cand_sparse, 2),
                "pooled_hbm_floor_us": round(pooled_hbm_sparse, 2),
                "pooled_speedup": round(pooled_speedup, 4),
                "pooled_hbm_efficiency": round(pooled_hbm_eff, 4),
                "group_speedups": group_speedups,
                "min_group_speedup_floor": MIN_GROUP_SPEEDUP,
                "score": score,
                "per_case": sparse_per_case,
            }

            if score <= 0.0:
                return _fail_closed(
                    f"sparse_speedup_below_floor:speedup={pooled_speedup:.4f}<=floor={SPEEDUP_FLOOR}",
                    diagnostics,
                )

            # Hard Gate D (CR-3): Per-group sparse non-regression floor
            for grp, gsp in sorted(group_speedups.items()):
                if gsp < MIN_GROUP_SPEEDUP:
                    return _fail_closed(
                        f"sparse_group_regression:{grp}:speedup={gsp:.4f}<floor={MIN_GROUP_SPEEDUP}",
                        diagnostics,
                    )

            # Hard Gate C: Mathematical n_experts-invariance & live-base shared-memory budget
            if shm_violations:
                return _fail_closed(
                    f"shm_budget_exceeded:{shm_violations[0]}",
                    diagnostics,
                )

            rubric = {
                "hard_gates_passed": 1.0,
                "mmq_few_large_roofline": _smooth_log_score(
                    group_totals["mmq_few_large"]["base"],
                    group_totals["mmq_few_large"]["cand"],
                    group_totals["mmq_few_large"]["hbm"],
                ),
                "mmq_few_mid_roofline": _smooth_log_score(
                    group_totals["mmq_few_mid"]["base"],
                    group_totals["mmq_few_mid"]["cand"],
                    group_totals["mmq_few_mid"]["hbm"],
                ),
                "mmq_mmf_tiles_roofline": _smooth_log_score(
                    group_totals["mmq_mmf_tiles"]["base"],
                    group_totals["mmq_mmf_tiles"]["cand"],
                    group_totals["mmq_mmf_tiles"]["hbm"],
                ),
                "pooled_roofline": score,
            }

            diagnostics["rubric"] = rubric
            diagnostics["reward"] = score
            diagnostics["verdict"] = "PASS"

            _write_file_nofollow(DIAG_JSON, json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", 0o644)
            write_float_reward_atomic(REWARD_TXT, score, rubric=rubric)
            print(
                f"[verifier] PASS reward={score:.6f} speedup={pooled_speedup:.3f}x "
                f"hbm_eff={pooled_hbm_eff:.4f} max_shm={max_observed_shm}B "
                f"(base={pooled_base_sparse:.1f}us cand={pooled_cand_sparse:.1f}us hbm={pooled_hbm_sparse:.1f}us)",
                flush=True,
            )
            return 0
    except Exception as exc:
        import traceback
        diagnostics["unhandled_traceback"] = traceback.format_exc()
        return _fail_closed(f"unhandled_verifier_error:{exc}", diagnostics)


if __name__ == "__main__":
    raise SystemExit(main())
