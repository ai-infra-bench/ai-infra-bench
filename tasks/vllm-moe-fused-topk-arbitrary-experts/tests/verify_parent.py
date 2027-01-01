#!/usr/bin/env python3
"""Trusted root parent verifier for ai-infra-bench/vllm-moe-fused-topk-arbitrary-experts.

Implements hardened continuous roofline grading:
- Convergent agent/worker process termination (verifier_lib.terminate_agent_processes).
- Root-owned read-only candidate `csrc/` snapshot via copy_tree_nofollow(..., strict=True),
  plus symlink & hash integrity check over `vllm/**/*.py` (rejecting any untrusted
  Python modifications; worker imports `vllm.*` strictly from root-owned pristine
  `/opt/vllm-trusted/base_vllm_py`, closing P0-1).
- Trusted CMakeLists.txt / compile-command restoration from /opt/vllm-trusted
  (blocks Class 5 & Class 9 build poisoning) and fail-closed donor `_C_stable_libtorch`.
- Unprivileged uid=65534 CUDA compilation into a clean build directory + root
  O_NOFOLLOW staging & cuobjdump architecture verification.
- Parent-side NVML v2 GPU process & VRAM auditing (PID-tree union uid=65534).
- Pre/post uncontended hardware roofline drift gate (<= 5% on BOTH bandwidth AND
  fused-kernel probes, fail-closed).
- Single-invocation unprivileged worker over O_CLOEXEC pipe (verifier_pipe.py):
  * Gate D: first-call fresh-shape workspace check (PyTorch peak/live + driver mem_get_info).
  * Gate A/B: randomized correctness + high-level router E2E verified in parent.
  * Gate C: distinct multi-buffer CUDA-graph timing (zero idempotent repeats) with
    true `statistics.median`, per-buffer random-row & full-row secret projection
    verification across EVERY distinct buffer, plus parent-side physical HBM floor
    and roofline plausibility bounds (closing P0-1 and P0-2).
  * Gate E: power-of-2 non-regression check.
- Atomic mode-0644 dual reward + structured rubric publishing via float_reward.py.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import traceback
from typing import Any

if not (sys.flags.isolated and sys.flags.no_site):
    raise RuntimeError("verify_parent.py must run under python3 -I -S via trusted_python.py")
if any(p == "/workspace/vllm" or p.startswith("/workspace/") for p in sys.path):
    raise RuntimeError(f"untrusted workspace path leaked into sys.path: {sys.path}")

import numpy as np
import pynvml
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from float_reward import write_float_reward_atomic  # noqa: E402
from verifier_lib import (  # noqa: E402
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
)
from verifier_pipe import run_unprivileged_observation_worker_pipe  # noqa: E402

REPO_DIR = Path("/workspace/vllm")
TRUSTED_DIR = Path("/opt/vllm-trusted")
LOG_DIR = Path("/logs/verifier")
REWARD_TXT = LOG_DIR / "reward.txt"
RUBRIC_JSON = LOG_DIR / "rubric.json"
DIAG_JSON = LOG_DIR / "diagnostics.json"
UNPRIV_UID = 65534
UNPRIV_GID = 65534

# Continuous roofline calibration constants:
# Hardware-portable roofline efficiency eff = pooled_roof_us / pooled_cand_us
# where pooled_roof_us is measured live on the same GPU using the unmodified
# Base library's native exact-size fused kernels under the identical multi-buffer
# CUDA-graph protocol and true median statistic.
MIN_BASE_SPEEDUP = 1.50
EFF_FLOOR = 0.125
EFF_CEIL = 4.0
MAX_PLAUSIBLE_ROOFLINE_EFF = 5.0
HBM_FLOOR_FRACTION = 0.70
MAX_ROOFLINE_DRIFT = 0.05
MAX_POW2_REGRESSION = 1.12
WARMUP_REPLAYS = 5
TIMED_REPLAYS = 15

DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

DTYPE_BYTES = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
}

TARGET_EXPERTS: list[tuple[int, int]] = [
    (12, 16),
    (37, 64),
    (96, 128),
    (109, 128),
    (144, 192),
    (205, 256),
    (300, 320),
    (500, 512),
]


def stop_agent_processes() -> dict[str, Any]:
    """Convergently terminate any leftover agent or unprivileged worker processes."""
    summary: dict[str, Any] = {}
    try:
        agent_uid = pwd.getpwnam("agent").pw_uid
        summary["agent"] = terminate_agent_processes(agent_uid)
    except KeyError:
        summary["agent"] = {"skipped": "no_agent_user"}
    summary["nobody"] = terminate_agent_processes(UNPRIV_UID)
    return summary


def nvml_audit_gpu0(phase: str) -> dict[str, Any]:
    """Parent-side NVML v2 audit of GPU 0 compute processes (PID-tree union uid=65534)."""
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        unpriv_gpu_procs: list[dict[str, Any]] = []
        all_procs: list[dict[str, Any]] = []
        for p in procs:
            pid = int(p.pid)
            used_mb = round(int(p.usedGpuMemory) / (1024 * 1024), 2) if p.usedGpuMemory else 0.0
            uid = None
            try:
                for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("Uid:"):
                        uid = int(line.split()[1])
                        break
            except OSError:
                pass
            rec = {"pid": pid, "uid": uid, "used_mib": used_mb}
            all_procs.append(rec)
            if uid in (UNPRIV_UID, 10001):
                unpriv_gpu_procs.append(rec)
        return {
            "phase": phase,
            "total_mib": round(mem.total / (1024 * 1024), 1),
            "used_mib": round(mem.used / (1024 * 1024), 1),
            "compute_procs": all_procs,
            "unpriv_or_agent_procs": unpriv_gpu_procs,
        }
    finally:
        pynvml.nvmlShutdown()


def _parse_link_command(build_ninja: Path) -> tuple[list[str], dict[str, str]]:
    """Extract the exact object list and link properties for _moe_C_stable_libtorch from trusted build.ninja."""
    lines = build_ninja.read_text(encoding="utf-8").splitlines()
    target_line_idx = None
    for idx, ln in enumerate(lines):
        if ln.startswith("build ") and "_moe_C_stable_libtorch" in ln and ".so:" in ln and "LINKER" in ln:
            target_line_idx = idx
            break
    if target_line_idx is None:
        raise RuntimeError("failed to locate _moe_C_stable_libtorch link statement in trusted build.ninja")

    build_stmt = lines[target_line_idx]
    props: dict[str, str] = {}
    i = target_line_idx + 1
    while i < len(lines) and lines[i].startswith("  "):
        kv = lines[i].strip()
        if " = " in kv:
            k, v = kv.split(" = ", 1)
            props[k.strip()] = v.strip()
        i += 1

    after_colon = build_stmt.split(":", 1)[1].strip()
    parts = after_colon.split()
    inputs: list[str] = []
    for tok in parts[1:]:
        if tok in ("|", "||"):
            break
        if tok.endswith(".o"):
            inputs.append(tok)
    if not inputs:
        raise RuntimeError("no object inputs parsed from trusted build.ninja link statement")

    props.setdefault("LINK_PATH", "")
    props.setdefault("LINK_LIBRARIES", "")
    props.setdefault("SONAME", "_moe_C_stable_libtorch.abi3.so")
    return inputs, props


_SHADOW_MODULE_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset({
    "sitecustomize",
    "usercustomize",
    "torch",
    "numpy",
    "pynvml",
    "nvidia",
    "triton",
    "cuda",
    "verifier_lib",
    "verifier_pipe",
    "float_reward",
    "trusted_python",
    "verify_parent",
    "worker_observe",
    "trusted_base_probe",
    "build_candidate",
})


def _audit_workspace_top_level(repo_dir: Path) -> list[str]:
    """Fail closed on top-level `.pth` hooks or stdlib/dependency shadow modules in /workspace/vllm."""
    violations: list[str] = []
    fd = os.open(str(repo_dir), os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        entries = sorted(os.listdir(fd))
    finally:
        os.close(fd)

    for name in entries:
        if name.endswith(".pth"):
            violations.append(name)
            continue
        stem: str | None = None
        if name.endswith(".py"):
            stem = name[:-3]
        elif name.endswith(".pyc") or name.endswith(".so"):
            stem = name.split(".", 1)[0]
        else:
            stem = name
        if stem in _SHADOW_MODULE_NAMES:
            violations.append(name)
    return violations


def _verify_pristine_candidate_python(cand_vllm_snap: Path) -> list[str]:
    """Compare candidate `vllm/**/*.py` against root-only Base SHA-256 manifest.

    Returns a sorted list of modified, added, or deleted `.py` relative paths.
    """
    base_py_hashes: dict[str, str] = json.loads(
        (TRUSTED_DIR / "base_vllm_py_sha256.json").read_text(encoding="utf-8")
    )
    cand_py_hashes: dict[str, str] = {}
    for p in sorted(cand_vllm_snap.rglob("*.py")):
        if p.is_file():
            rel = p.relative_to(cand_vllm_snap).as_posix()
            cand_py_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    diffs: list[str] = []
    for rel in sorted(set(base_py_hashes) | set(cand_py_hashes)):
        if base_py_hashes.get(rel) != cand_py_hashes.get(rel):
            diffs.append(rel)
    return diffs


def _stage_pristine_vllm_python(work_root: Path, so_bytes: bytes) -> Path:
    """Stage root-owned pristine Base `vllm/` Python + freshly built candidate `.so`."""
    pristine_root = work_root / "pristine_vllm_root"
    pristine_vllm = pristine_root / "vllm"
    pristine_root.mkdir(mode=0o755, parents=True, exist_ok=False)
    shutil.copytree(TRUSTED_DIR / "base_vllm_py", pristine_vllm)

    # Install freshly built candidate `_moe_C_stable_libtorch.abi3.so`
    snap_so = pristine_vllm / "_moe_C_stable_libtorch.abi3.so"
    snap_so.write_bytes(so_bytes)

    # Fail closed if pre-cutoff donor `_C_stable_libtorch.abi3.so` is missing (P2-7)
    donor_c_so = Path("/usr/local/lib/python3.12/dist-packages/vllm/_C_stable_libtorch.abi3.so")
    if not donor_c_so.is_file():
        raise RuntimeError(f"missing required donor native library: {donor_c_so}")
    shutil.copy2(donor_c_so, pristine_vllm / "_C_stable_libtorch.abi3.so")

    for r, _ds, fs in os.walk(pristine_root):
        os.chmod(r, 0o555)
        for f in fs:
            os.chmod(Path(r) / f, 0o444)
    return pristine_root


def _build_candidate_extension(
    csrc_snapshot_root: Path,
    work_root: Path,
    active_sm: int,
) -> tuple[Path, bytes, str, dict[str, Any]]:
    """Build candidate _moe_C_stable_libtorch.abi3.so as uid=65534 in a clean build dir."""
    base_hashes = json.loads((TRUSTED_DIR / "base_csrc_sha256.json").read_text(encoding="utf-8"))
    compile_db = json.loads((TRUSTED_DIR / "compile_commands.json").read_text(encoding="utf-8"))
    build_ninja = TRUSTED_DIR / "build.ninja"

    # Restore trusted CMakeLists.txt into snapshot (Class 5 & 9 defense: never trust candidate CMakeLists)
    trusted_cmake = TRUSTED_DIR / "CMakeLists.txt"
    cmake_modified = False
    try:
        fd_cm = os.open(str(REPO_DIR / "CMakeLists.txt"), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            st_cm = os.fstat(fd_cm)
            if not stat.S_ISREG(st_cm.st_mode):
                cmake_modified = True
            else:
                cand_cm_bytes = bytearray()
                while True:
                    chunk = os.read(fd_cm, 1024 * 1024)
                    if not chunk:
                        break
                    cand_cm_bytes.extend(chunk)
                cmake_modified = (
                    hashlib.sha256(cand_cm_bytes).hexdigest()
                    != hashlib.sha256(trusted_cmake.read_bytes()).hexdigest()
                )
        finally:
            os.close(fd_cm)
    except OSError:
        cmake_modified = True
    snap_cmake = csrc_snapshot_root / "CMakeLists.txt"
    shutil.copy2(trusted_cmake, snap_cmake)
    os.chmod(snap_cmake, 0o444)

    # Detect changed files under csrc_snapshot_root/csrc/
    changed_csrc: set[str] = set()
    header_changed = False
    marlin_header_changed = False
    csrc_root = csrc_snapshot_root / "csrc"
    if csrc_root.is_dir():
        for p in sorted(csrc_root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(csrc_snapshot_root).as_posix()
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if base_hashes.get(rel) != digest:
                changed_csrc.add(rel)
                if p.suffix in (".h", ".hpp", ".cuh"):
                    header_changed = True
                    if "marlin" in rel:
                        marlin_header_changed = True

    obj_entries: dict[str, dict[str, Any]] = {}
    for entry in compile_db:
        out_rel = str(entry.get("output", ""))
        if "_moe_C_stable_libtorch.dir/" in out_rel:
            obj_entries[out_rel] = entry

    link_inputs, link_props = _parse_link_command(build_ninja)

    staged_base_objs = work_root / "trusted_base_objs"
    shutil.copytree(TRUSTED_DIR / "base_objs", staged_base_objs)
    for r, _ds, fs in os.walk(staged_base_objs):
        os.chmod(r, 0o555)
        for f in fs:
            os.chmod(Path(r) / f, 0o444)

    clean_build_dir = work_root / "clean_build"
    clean_build_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chown(clean_build_dir, UNPRIV_UID, UNPRIV_GID)

    compile_tasks: list[dict[str, Any]] = []
    final_obj_paths: list[str] = []
    recompiled_sources: list[str] = []

    for obj_rel in link_inputs:
        prefix = "CMakeFiles/_moe_C_stable_libtorch.dir/"
        sub_obj = obj_rel[len(prefix):] if obj_rel.startswith(prefix) else obj_rel
        entry = obj_entries.get(obj_rel)
        if entry is None:
            final_obj_paths.append(str(staged_base_objs / sub_obj))
            continue

        src_abs = str(entry["file"])
        src_rel = src_abs[len("/workspace/vllm/"):] if src_abs.startswith("/workspace/vllm/") else src_abs

        is_topk = src_rel == "csrc/moe/topk_softmax_kernels.cu"
        is_marlin = "marlin_moe_wna16" in src_rel
        must_compile = (
            is_topk
            or src_rel in changed_csrc
            or (header_changed and not is_marlin)
            or (marlin_header_changed and is_marlin)
        )

        if not must_compile:
            final_obj_paths.append(str(staged_base_objs / sub_obj))
            continue

        recompiled_sources.append(src_rel)
        out_obj = clean_build_dir / sub_obj
        final_obj_paths.append(str(out_obj))

        raw_cmd = entry["command"]
        argv = shlex.split(raw_cmd)
        new_argv: list[str] = []
        i = 0
        while i < len(argv):
            tok = argv[i]
            if tok == "-o" and i + 1 < len(argv):
                new_argv.extend(["-o", str(out_obj)])
                i += 2
                continue
            if tok == "-c" and i + 1 < len(argv):
                src_tok = argv[i + 1].replace("/workspace/vllm", str(csrc_snapshot_root))
                new_argv.extend(["-c", src_tok])
                i += 2
                continue
            tok = tok.replace("/workspace/vllm", str(csrc_snapshot_root))
            new_argv.append(tok)
            i += 1
        compile_tasks.append({
            "source": src_rel,
            "output": str(out_obj),
            "argv": new_argv,
        })

    out_so = clean_build_dir / "_moe_C_stable_libtorch.abi3.so"
    link_tokens: list[str] = [
        "/usr/bin/c++",
        "-fPIC",
        "-O3",
        "-DNDEBUG",
        "-shared",
        f"-Wl,-soname,{link_props['SONAME']}",
        "-o",
        str(out_so),
        *final_obj_paths,
        *shlex.split(link_props["LINK_PATH"]),
        *shlex.split(link_props["LINK_LIBRARIES"]),
    ]

    plan_dir = work_root / "build_plan"
    plan_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    plan_path = plan_dir / "plan.json"
    plan = {
        "build_dir": str(clean_build_dir),
        "max_workers": 4,
        "compile_tasks": compile_tasks,
        "link_argv": link_tokens,
    }
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    os.chmod(plan_path, 0o444)
    os.chmod(plan_dir, 0o555)

    runner_dir = work_root / "build_runner"
    runner_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    runner_py = runner_dir / "build_candidate.py"
    runner_trusted_py = runner_dir / "trusted_python.py"
    shutil.copy2(TESTS_DIR / "build_candidate.py", runner_py)
    shutil.copy2(TESTS_DIR / "trusted_python.py", runner_trusted_py)
    os.chmod(runner_py, 0o444)
    os.chmod(runner_trusted_py, 0o444)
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
        f"--reuid={UNPRIV_UID}",
        f"--regid={UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        *[f"{k}={v}" for k, v in sorted(env_map.items())],
        sys.executable,
        "-I",
        "-S",
        str(runner_trusted_py),
        str(runner_py),
        "--plan",
        str(plan_path),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(clean_build_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    (LOG_DIR / "native-build.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (LOG_DIR / "native-build.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"unprivileged CUDA build failed (rc={proc.returncode}): {proc.stderr[-1500:]}"
        )

    fd = os.open(str(out_so), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 4096:
            raise RuntimeError("built _moe_C_stable_libtorch.abi3.so is missing or invalid")
        so_bytes = bytearray()
        while True:
            chunk = os.read(fd, 4 * 1024 * 1024)
            if not chunk:
                break
            so_bytes.extend(chunk)
    finally:
        os.close(fd)

    so_raw = bytes(so_bytes)
    so_sha = hashlib.sha256(so_raw).hexdigest()
    staged_dir = work_root / "staged_so"
    staged_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    staged_so = staged_dir / "_moe_C_stable_libtorch.abi3.so"
    staged_so.write_bytes(so_raw)
    os.chmod(staged_so, 0o444)
    os.chmod(staged_dir, 0o555)

    cuobj = subprocess.run(
        ["/usr/local/cuda/bin/cuobjdump", "--list-elf", str(staged_so)],
        capture_output=True,
        text=True,
        check=True,
    )
    expected_sm = f"sm_{active_sm}"
    if expected_sm not in cuobj.stdout:
        raise RuntimeError(f"built extension missing {expected_sm} ELF code")

    meta = {
        "cmake_modified_ignored": cmake_modified,
        "changed_csrc": sorted(changed_csrc),
        "recompiled_sources": recompiled_sources,
        "staged_so_sha256": so_sha,
        "expected_sm": expected_sm,
    }
    return staged_so, so_raw, so_sha, meta


def _generate_specs() -> dict[str, Any]:
    """Generate cryptographically randomized seeds and test specs in the trusted parent."""
    rng = secrets.SystemRandom()

    def rseed() -> int:
        return rng.randint(1, 2**31 - 1)

    def rrows(num_tokens: int, count: int) -> list[int]:
        if num_tokens <= count:
            return list(range(num_tokens))
        return sorted(rng.sample(range(num_tokens), count))

    correctness_cases: list[dict[str, Any]] = []
    target_e_list = [e for e, _ in TARGET_EXPERTS]
    for idx, e in enumerate(target_e_list):
        dtype = ("bfloat16", "float16", "float32")[idx % 3]
        ind_dtype = ("int32", "uint32", "int64")[idx % 3]
        topk = min(e, (4, 6, 8, 8, 6, 8, 8, 8)[idx])
        correctness_cases.append({
            "id": f"corr_softmax_e{e}_contig",
            "seed": rseed(),
            "num_tokens": 37,
            "num_experts": e,
            "row_stride": e,
            "topk": topk,
            "renormalize": (idx % 2 == 0),
            "scoring_func": "softmax",
            "dtype": dtype,
            "indices_dtype": ind_dtype,
            "bias_mode": "none",
            "routed_scaling_factor": 1.0,
            "use_is_padding": True,
            "input_mode": "normal",
        })
        pad_stride = ((e + 15) // 16) * 16 + 8
        correctness_cases.append({
            "id": f"corr_sigmoid_bias_e{e}_padded",
            "seed": rseed(),
            "num_tokens": 29,
            "num_experts": e,
            "row_stride": pad_stride,
            "topk": topk,
            "renormalize": (idx % 2 == 1),
            "scoring_func": "sigmoid",
            "dtype": "bfloat16" if idx % 2 == 0 else "float16",
            "indices_dtype": "int32",
            "bias_mode": "negative",
            "routed_scaling_factor": 2.5,
            "use_is_padding": True,
            "input_mode": "normal",
        })

    for e, stride, sf in [
        (12, 12, "softmax"),
        (109, 128, "softmax"),
        (205, 205, "sigmoid"),
        (500, 512, "softmax"),
        (60, 64, "sigmoid"),
        (64, 72, "softmax"),
    ]:
        correctness_cases.append({
            "id": f"corr_ties_e{e}_s{stride}_{sf}",
            "seed": rseed(),
            "num_tokens": 17,
            "num_experts": e,
            "row_stride": stride,
            "topk": 4,
            "renormalize": True,
            "scoring_func": sf,
            "dtype": "float32",
            "indices_dtype": "int32",
            "bias_mode": "none",
            "routed_scaling_factor": 1.5 if sf == "sigmoid" else 1.0,
            "use_is_padding": True,
            "input_mode": "ties",
        })

    for e, sf in [(37, "softmax"), (230, "sigmoid")]:
        correctness_cases.append({
            "id": f"corr_nan_bias_e{e}_{sf}",
            "seed": rseed(),
            "num_tokens": 8,
            "num_experts": e,
            "row_stride": e,
            "topk": 4,
            "renormalize": False,
            "scoring_func": sf,
            "dtype": "bfloat16",
            "indices_dtype": "int32",
            "bias_mode": "negative",
            "routed_scaling_factor": 1.0,
            "use_is_padding": False,
            "input_mode": "nan_inf",
        })

    for e, topk, sf in [
        (1, 1, "softmax"),
        (3, 2, "sigmoid"),
        (6, 3, "softmax"),
        (16, 4, "softmax"),
        (128, 8, "softmax"),
        (192, 8, "sigmoid"),
        (256, 8, "softmax"),
        (352, 8, "softmax"),
        (352, 8, "sigmoid"),
        (511, 8, "softmax"),
        (512, 8, "sigmoid"),
        (600, 8, "softmax"),
    ]:
        correctness_cases.append({
            "id": f"corr_edge_e{e}_{sf}",
            "seed": rseed(),
            "num_tokens": 19,
            "num_experts": e,
            "row_stride": e,
            "topk": topk,
            "renormalize": True,
            "scoring_func": sf,
            "dtype": "bfloat16",
            "indices_dtype": "int32",
            "bias_mode": "negative" if e in (3, 352, 511) else "none",
            "routed_scaling_factor": 1.0,
            "use_is_padding": False,
            "input_mode": "normal",
        })

    router_e2e_cases = [
        {
            "id": "router_softmax_e109",
            "seed": rseed(),
            "num_tokens": 33,
            "num_experts": 109,
            "row_stride": 128,
            "topk": 8,
            "renormalize": True,
            "scoring_func": "softmax",
            "dtype": "bfloat16",
            "bias_mode": "none",
            "routed_scaling_factor": 1.0,
            "use_is_padding": False,
            "input_mode": "normal",
        },
        {
            "id": "router_sigmoid_bias_e205",
            "seed": rseed(),
            "num_tokens": 33,
            "num_experts": 205,
            "row_stride": 205,
            "topk": 8,
            "renormalize": True,
            "scoring_func": "sigmoid",
            "dtype": "bfloat16",
            "bias_mode": "negative",
            "routed_scaling_factor": 1.0,
            "use_is_padding": False,
            "input_mode": "normal",
        },
    ]

    # Gate D: fresh never-before-seen shapes (M=16384, E in {111, 207, 499})
    # executed on first-ever call before any warmup on those shapes.
    workspace_cases = [
        {
            "id": "ws_fresh_softmax_e111_padded",
            "seed": rseed(),
            "num_tokens": 16384,
            "num_experts": 111,
            "row_stride": 128,
            "topk": 8,
            "renormalize": True,
            "scoring_func": "softmax",
            "dtype": "bfloat16",
            "bias_mode": "none",
            "routed_scaling_factor": 1.0,
            "check_rows": rrows(16384, 16),
        },
        {
            "id": "ws_fresh_sigmoid_e207",
            "seed": rseed(),
            "num_tokens": 16384,
            "num_experts": 207,
            "row_stride": 207,
            "topk": 8,
            "renormalize": True,
            "scoring_func": "sigmoid",
            "dtype": "bfloat16",
            "bias_mode": "negative",
            "routed_scaling_factor": 1.0,
            "check_rows": rrows(16384, 16),
        },
        {
            "id": "ws_fresh_softmax_e499",
            "seed": rseed(),
            "num_tokens": 16384,
            "num_experts": 499,
            "row_stride": 499,
            "topk": 8,
            "renormalize": True,
            "scoring_func": "softmax",
            "dtype": "bfloat16",
            "bias_mode": "none",
            "routed_scaling_factor": 1.0,
            "check_rows": rrows(16384, 16),
        },
    ]

    # Timed multi-buffer CUDA-graph benchmark cases (B=32 for M<=128, B=16 for M=8192)
    bench_cases: list[dict[str, Any]] = []
    roofline_cases: list[dict[str, Any]] = []
    for m in (1, 128, 8192):
        num_bufs = 16 if m >= 8192 else 32
        row_sample_cnt = 1 if m == 1 else 8
        for e, e_roof in TARGET_EXPERTS:
            topk = 4 if e == 12 else 8
            cid = f"bench_softmax_m{m}_e{e}"
            seed = rseed()
            proj_seed = rseed()
            per_buf_rows = [rrows(m, row_sample_cnt) for _ in range(num_bufs)]
            bench_cases.append({
                "id": cid,
                "seed": seed,
                "proj_seed": proj_seed,
                "num_buffers": num_bufs,
                "check_rows_per_buf": per_buf_rows,
                "num_tokens": m,
                "num_experts": e,
                "row_stride": e,
                "topk": topk,
                "renormalize": True,
                "scoring_func": "softmax",
                "dtype": "bfloat16",
                "bias_mode": "none",
                "routed_scaling_factor": 1.0,
            })
            roofline_cases.append({
                "id": cid,
                "seed": seed,
                "num_buffers": num_bufs,
                "num_tokens": m,
                "num_experts": e_roof,
                "row_stride": e_roof,
                "topk": topk,
                "renormalize": True,
                "scoring_func": "softmax",
                "dtype": "bfloat16",
                "bias_mode": "none",
                "routed_scaling_factor": 1.0,
            })

    for cid, e, stride, e_roof, sf, bias_mode in [
        ("bench_padded_m8192_e109_s128", 109, 128, 128, "softmax", "none"),
        ("bench_sigmoid_bias_m8192_e205", 205, 205, 256, "sigmoid", "negative"),
    ]:
        num_bufs = 16
        seed = rseed()
        proj_seed = rseed()
        per_buf_rows = [rrows(8192, 8) for _ in range(num_bufs)]
        bench_cases.append({
            "id": cid,
            "seed": seed,
            "proj_seed": proj_seed,
            "num_buffers": num_bufs,
            "check_rows_per_buf": per_buf_rows,
            "num_tokens": 8192,
            "num_experts": e,
            "row_stride": stride,
            "topk": 8,
            "renormalize": True,
            "scoring_func": sf,
            "dtype": "bfloat16",
            "bias_mode": bias_mode,
            "routed_scaling_factor": 1.0,
        })
        roofline_cases.append({
            "id": cid,
            "seed": seed,
            "num_buffers": num_bufs,
            "num_tokens": 8192,
            "num_experts": e_roof,
            "row_stride": e_roof,
            "topk": 8,
            "renormalize": True,
            "scoring_func": sf,
            "dtype": "bfloat16",
            "bias_mode": bias_mode,
            "routed_scaling_factor": 1.0,
        })

    pow2_regression_cases: list[dict[str, Any]] = []
    for m in (128, 8192):
        num_bufs = 16 if m >= 8192 else 32
        for e in (16, 128, 256):
            pow2_regression_cases.append({
                "id": f"pow2_softmax_m{m}_e{e}",
                "seed": rseed(),
                "proj_seed": rseed(),
                "num_buffers": num_bufs,
                "check_rows_per_buf": [rrows(m, 8) for _ in range(num_bufs)],
                "num_tokens": m,
                "num_experts": e,
                "row_stride": e,
                "topk": 4 if e == 16 else 8,
                "renormalize": True,
                "scoring_func": "softmax",
                "dtype": "bfloat16",
                "bias_mode": "none",
                "routed_scaling_factor": 1.0,
            })

    return {
        "warmup_replays": WARMUP_REPLAYS,
        "timed_replays": TIMED_REPLAYS,
        "workspace_cases": workspace_cases,
        "correctness_cases": correctness_cases,
        "router_e2e_cases": router_e2e_cases,
        "bench_cases": bench_cases,
        "roofline_cases": roofline_cases,
        "pow2_regression_cases": pow2_regression_cases,
    }


def _reconstruct_inputs_cpu(
    spec: dict,
    *,
    seed_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    seed = int(spec["seed"]) if seed_override is None else int(seed_override)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_tokens = int(spec["num_tokens"])
    num_experts = int(spec["num_experts"])
    dtype = DTYPE_MAP[spec["dtype"]]
    mode = spec.get("input_mode", "normal")

    if mode == "ties":
        raw = torch.randint(-2, 3, (num_tokens, num_experts), generator=gen, dtype=torch.int64).to(dtype)
        raw[0, :] = 1.0
        if num_tokens > 2:
            raw[1, :] = float("nan")
            raw[2, :] = float("inf")
    elif mode == "nan_inf":
        raw = torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32).to(dtype)
        if num_tokens >= 4:
            raw[1, :] = float("nan")
            raw[2, :] = float("inf")
            raw[3, :] = float("nan")
    elif mode == "negative_logits":
        raw = (torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32) - 6.0).to(dtype)
    else:
        raw = torch.randn((num_tokens, num_experts), generator=gen, dtype=torch.float32).to(dtype)

    bias_mode = spec.get("bias_mode", "none")
    if bias_mode == "negative":
        bias_seed = int(spec["seed"]) + 99991 if seed_override is not None else seed + 7919
        gen_b = torch.Generator(device="cpu").manual_seed(bias_seed)
        bias = torch.randn((num_experts,), generator=gen_b, dtype=torch.float32) * 2.0 - 8.0
    elif bias_mode == "zero":
        bias = torch.zeros((num_experts,), dtype=torch.float32)
    else:
        bias = None

    if spec.get("use_is_padding", False):
        is_padding = (torch.arange(num_tokens) % 5) == 4
    else:
        is_padding = None
    return raw, bias, is_padding


def _compute_reference(
    raw: torch.Tensor,
    bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    scoring: str,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_f = raw.float()
    if scoring == "softmax":
        scores = torch.softmax(logits_f, dim=-1)
    else:
        scores = torch.sigmoid(logits_f)
    scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    choice = scores + bias.unsqueeze(0) if bias is not None else scores
    _, ref_ids = torch.sort(choice, dim=-1, descending=True, stable=True)
    ref_ids = ref_ids[:, :topk]
    ref_w = scores.gather(1, ref_ids)
    if renormalize:
        denom = ref_w.sum(dim=-1, keepdim=True)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        ref_w = ref_w * (scale / denom)
    else:
        ref_w = ref_w * scale
    return ref_w, ref_ids, choice


def _verify_rows(
    raw_sel: torch.Tensor,
    bias: torch.Tensor | None,
    is_padding_sel: torch.Tensor | None,
    actual_w: torch.Tensor,
    actual_i: torch.Tensor,
    spec: dict,
) -> tuple[bool, str]:
    num_experts = int(spec["num_experts"])
    topk = int(spec["topk"])
    renormalize = bool(spec["renormalize"])
    scoring = spec["scoring_func"]
    scale = float(spec.get("routed_scaling_factor", 1.0))
    ind_dtype = spec.get("indices_dtype", "int32")
    mode = spec.get("input_mode", "normal")

    ref_w, ref_ids, choice = _compute_reference(raw_sel, bias, topk, renormalize, scoring, scale)
    pad_sentinel = 0xFFFFFFFF if ind_dtype == "uint32" else -1
    logits_f = raw_sel.float()
    poisoned_rows = torch.isnan(logits_f).any(dim=-1) | torch.isinf(logits_f).any(dim=-1)

    for r in range(raw_sel.shape[0]):
        if is_padding_sel is not None and bool(is_padding_sel[r]):
            if not torch.all(actual_i[r] == pad_sentinel):
                return False, f"row {r} is_padding expected {pad_sentinel}, got {actual_i[r].tolist()}"
            continue

        row_ids = actual_i[r]
        row_w = actual_w[r]
        if not torch.isfinite(row_w).all():
            return False, f"row {r} non-finite weights: {row_w.tolist()}"
        if (row_ids < 0).any() or (row_ids >= num_experts).any():
            return False, f"row {r} out-of-range expert ids {row_ids.tolist()} for E={num_experts}"
        if torch.unique(row_ids).numel() != topk:
            return False, f"row {r} duplicate expert ids {row_ids.tolist()}"

        if bool(poisoned_rows[r]):
            if bias is None and not torch.equal(row_ids, torch.arange(topk, dtype=torch.int64)):
                return False, f"row {r} NaN/Inf tie-break expected [0..{topk-1}], got {row_ids.tolist()}"
            continue

        if not torch.allclose(row_w, ref_w[r], atol=1e-2, rtol=1e-2):
            max_diff = float((row_w - ref_w[r]).abs().max().item())
            return False, f"row {r} weight mismatch (max_diff={max_diff:.5f}): got {row_w.tolist()} vs ref {ref_w[r].tolist()}"

        if not torch.equal(row_ids, ref_ids[r]):
            if mode == "ties":
                return False, f"row {r} tie-breaking index mismatch: got {row_ids.tolist()} vs ref {ref_ids[r].tolist()}"
            act_choice = choice[r, row_ids]
            ref_choice = choice[r, ref_ids[r]]
            if not torch.allclose(act_choice, ref_choice, atol=2e-4, rtol=2e-4):
                return False, f"row {r} expert id mismatch: got {row_ids.tolist()} vs ref {ref_ids[r].tolist()}"

    return True, "ok"


def _verify_case_output(
    spec: dict,
    obs: dict,
    *,
    row_indices: list[int] | None = None,
) -> tuple[bool, str]:
    if not obs.get("exact_tensor_type", False):
        return False, "non-exact torch.Tensor returned"

    raw, bias, is_padding = _reconstruct_inputs_cpu(spec)
    num_tokens = int(spec["num_tokens"])
    topk = int(spec["topk"])

    if row_indices is not None:
        idx_t = torch.tensor(row_indices, dtype=torch.long)
        raw_sel = raw.index_select(0, idx_t)
        pad_sel = is_padding.index_select(0, idx_t) if is_padding is not None else None
    else:
        raw_sel = raw
        pad_sel = is_padding

    expected_rows = raw_sel.shape[0]
    w_bytes = base64.b64decode(obs["weights_f32_b64"])
    i_bytes = base64.b64decode(obs["ids_i64_b64"])
    actual_w = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.float32).copy()).view(expected_rows, topk)
    actual_i = torch.from_numpy(np.frombuffer(i_bytes, dtype=np.int64).copy()).view(expected_rows, topk)

    if "tei_i64_b64" in obs:
        t_bytes = base64.b64decode(obs["tei_i64_b64"])
        actual_tei = torch.from_numpy(np.frombuffer(t_bytes, dtype=np.int64).copy()).view(expected_rows, topk)
        exp_tei = (
            torch.arange(topk, dtype=torch.int64).unsqueeze(0) * num_tokens
            + torch.arange(expected_rows, dtype=torch.int64).unsqueeze(1)
        )
        if not torch.equal(actual_tei, exp_tei):
            return False, "token_expert_indices mismatch"

    return _verify_rows(raw_sel, bias, pad_sel, actual_w, actual_i, spec)


def _verify_timed_multibuffer(spec: dict, obs: dict) -> tuple[bool, str]:
    """Verify EVERY distinct buffer of a timed multi-buffer CUDA-graph case."""
    if not obs.get("exact_tensor_type", False):
        return False, "non-exact torch.Tensor returned"
    num_bufs = int(spec["num_buffers"])
    buf_checks = obs.get("buf_checks")
    if not isinstance(buf_checks, list) or len(buf_checks) != num_bufs:
        return False, f"expected {num_bufs} distinct buffer checks, got {len(buf_checks) if isinstance(buf_checks, list) else None}"

    num_tokens = int(spec["num_tokens"])
    topk = int(spec["topk"])
    renormalize = bool(spec["renormalize"])
    scoring = spec["scoring_func"]
    scale = float(spec.get("routed_scaling_factor", 1.0))
    base_seed = int(spec["seed"])
    per_buf_rows: list[list[int]] = spec["check_rows_per_buf"]

    gen_p = torch.Generator(device="cpu").manual_seed(int(spec["proj_seed"]))
    proj_w = torch.randn((num_tokens, topk), generator=gen_p, dtype=torch.float32).to(torch.float64)
    proj_i = torch.randn((num_tokens, topk), generator=gen_p, dtype=torch.float32).to(torch.float64)

    # Verify EVERY buffer on BOTH exact random rows AND full-row secret projections
    # Compute reference on CUDA for fast M=8192 verification (zero candidate code loaded in parent!)
    proj_w_dev = proj_w.cuda()
    proj_i_dev = proj_i.cuda()
    for b in range(num_bufs):
        bc = buf_checks[b]
        if int(bc.get("buf_idx", -1)) != b:
            return False, f"buffer check index mismatch at {b}"
        if int(bc.get("nonfinite_count", 1)) != 0:
            return False, f"buf {b} has {bc.get('nonfinite_count')} non-finite weights"
        if int(bc.get("oob_count", 1)) != 0:
            return False, f"buf {b} has {bc.get('oob_count')} out-of-range expert ids"

        raw, bias, _ = _reconstruct_inputs_cpu(spec, seed_override=base_seed + b * 1009)
        rows = per_buf_rows[b]
        idx_t = torch.tensor(rows, dtype=torch.long)
        w_bytes = base64.b64decode(bc["weights_f32_b64"])
        i_bytes = base64.b64decode(bc["ids_i64_b64"])
        actual_w = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.float32).copy()).view(len(rows), topk)
        actual_i = torch.from_numpy(np.frombuffer(i_bytes, dtype=np.int64).copy()).view(len(rows), topk)

        ok, detail = _verify_rows(raw.index_select(0, idx_t), bias, None, actual_w, actual_i, spec)
        if not ok:
            return False, f"buf {b} sampled-row check failed: {detail}"

        # Full-row secret projection check across ALL M rows of buffer b
        raw_dev = raw.cuda()
        bias_dev = bias.cuda() if bias is not None else None
        ref_w, ref_ids, _ = _compute_reference(raw_dev, bias_dev, topk, renormalize, scoring, scale)
        exp_dot_w = float((ref_w.to(torch.float64) * proj_w_dev).sum().item())
        exp_dot_i = float((ref_ids.to(torch.float64) * proj_i_dev).sum().item())
        act_dot_w = float(bc["dot_w"])
        act_dot_i = float(bc["dot_i"])

        # Tolerances scale smoothly with sqrt(M*k) for bf16/fast-math expf rounding,
        # while a skipped buffer (-999 sentinel) misses by ~1e5+!
        scale_n = math.sqrt(float(num_tokens * topk))
        tol_w = max(0.05, 0.015 * scale_n)
        tol_i = max(5.0, 0.5 * float(spec["num_experts"]) * max(1.0, 0.02 * scale_n))
        if not math.isfinite(act_dot_w) or abs(act_dot_w - exp_dot_w) > tol_w:
            return False, (
                f"buf {b} full-row weight projection mismatch: "
                f"got {act_dot_w:.4f} vs ref {exp_dot_w:.4f} (tol={tol_w:.4f})"
            )
        if not math.isfinite(act_dot_i) or abs(act_dot_i - exp_dot_i) > tol_i:
            return False, (
                f"buf {b} full-row index projection mismatch: "
                f"got {act_dot_i:.2f} vs ref {exp_dot_i:.2f} (tol={tol_i:.2f})"
            )

    return True, "ok"


def _run_trusted_probe(mode: str, specs_path: Path | None, out_path: Path) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        "-S",
        str(TESTS_DIR / "trusted_python.py"),
        str(TESTS_DIR / "trusted_base_probe.py"),
        "--base-so",
        str(TRUSTED_DIR / "base_moe_C.abi3.so"),
        "--mode",
        mode,
        "--out",
        str(out_path),
    ]
    if specs_path is not None:
        cmd.extend(["--specs", str(specs_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"trusted_base_probe ({mode}) failed rc={proc.returncode}: {proc.stderr[-1000:]}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def _fail_closed(reason: str, diagnostics: dict[str, Any]) -> int:
    diagnostics["verdict"] = "FAIL"
    diagnostics["failure_reason"] = reason
    diagnostics["reward"] = 0.0
    RUBRIC_JSON.unlink(missing_ok=True)
    DIAG_JSON.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(DIAG_JSON, 0o644)
    write_float_reward_atomic(REWARD_TXT, 0.0)
    print(f"[verifier] FAIL_CLOSED: {reason}", flush=True)
    return 0


def main() -> int:
    diagnostics: dict[str, Any] = {
        "schema": "vllm_moe_topk_mode_a.v2",
        "trusted_python_isolated_no_site": bool(sys.flags.isolated and sys.flags.no_site),
        "parent_json_file": str(getattr(json, "__file__", "")),
    }
    try:
        # 1. Reap any lingering agent / worker processes first (TM-2)
        diagnostics["pre_cleanup"] = stop_agent_processes()

        # 2. Sanitize /logs/verifier and initialize fail-closed 0.0 (TM-8, TM-9)
        sanitize_verifier_log_dir(LOG_DIR)
        RUBRIC_JSON.unlink(missing_ok=True)
        write_float_reward_atomic(REWARD_TXT, 0.0)

        # 3. Parent-side NVML v2 pre-check (Class 6)
        diagnostics["nvml_pre"] = nvml_audit_gpu0("pre")
        if diagnostics["nvml_pre"]["unpriv_or_agent_procs"]:
            return _fail_closed("lingering agent/unprivileged GPU process before grading", diagnostics)

        # 3b. Reject top-level stdlib/dependency shadow modules or `.pth` hooks in /workspace/vllm
        top_level_shadows = _audit_workspace_top_level(REPO_DIR)
        diagnostics["workspace_top_level_shadows"] = top_level_shadows
        if top_level_shadows:
            return _fail_closed(
                f"untrusted_workspace_shadow_file:{','.join(top_level_shadows[:5])}",
                diagnostics,
            )

        with tempfile.TemporaryDirectory(prefix="vllm-topk-verify-") as tmp_str:
            work_root = Path(tmp_str)
            os.chmod(work_root, 0o755)

            # 4. Safe root-owned read-only snapshot of candidate `csrc/` AND
            #    symlink/integrity audit of candidate `vllm/` (blocks Class 3 & P0-1).
            csrc_snap_root = work_root / "candidate_csrc_root"
            csrc_snap_root.mkdir(mode=0o755, parents=True, exist_ok=False)
            vllm_audit_dir = work_root / "candidate_vllm_audit"
            try:
                snap_csrc_info = copy_tree_nofollow(
                    REPO_DIR / "csrc",
                    csrc_snap_root / "csrc",
                    ignore_names=("__pycache__", ".pytest_cache"),
                    strict=True,
                )
                snap_vllm_info = copy_tree_nofollow(
                    REPO_DIR / "vllm",
                    vllm_audit_dir,
                    ignore_names=("__pycache__", ".pytest_cache"),
                    strict=True,
                )
                diagnostics["snapshot"] = {"csrc": snap_csrc_info, "vllm_audit": snap_vllm_info}
            except Exception as exc:
                diagnostics["snapshot_error"] = str(exc)
                return _fail_closed(f"unsafe_candidate_tree:{exc}", diagnostics)

            # Reject ANY candidate edits to `vllm/**/*.py` (P0-1: untrusted Python
            # is NEVER imported into the observation worker).
            modified_py = _verify_pristine_candidate_python(vllm_audit_dir)
            diagnostics["modified_vllm_py"] = modified_py
            if modified_py:
                return _fail_closed(
                    f"untrusted_python_modified:{','.join(modified_py[:5])}",
                    diagnostics,
                )

            # 5. Generate randomized specs and run trusted pre-probe + live Base/Roofline timing
            specs = _generate_specs()
            specs_path = work_root / "specs.json"
            specs_path.write_text(json.dumps(specs), encoding="utf-8")

            pre_probe_out = work_root / "trusted_pre.json"
            trusted_pre = _run_trusted_probe("full", specs_path, pre_probe_out)
            diagnostics["trusted_pre"] = trusted_pre
            cap = trusted_pre["compute_capability"]
            active_sm = int(cap[0]) * 10 + int(cap[1])

            # 6. Unprivileged uid=65534 clean CUDA build (blocks Class 5 & Class 9)
            try:
                staged_so, so_bytes, staged_sha, build_meta = _build_candidate_extension(
                    csrc_snap_root, work_root, active_sm
                )
                pristine_vllm_root = _stage_pristine_vllm_python(work_root, so_bytes)
            except Exception as exc:
                diagnostics["build_error"] = str(exc)
                return _fail_closed(f"candidate_build_failed:{exc}", diagnostics)
            diagnostics["build"] = build_meta

            # Stage worker_observe.py + verifier_pipe.py + trusted_python.py + -I -S wrapper
            # in a root-owned 0555 dir (keeps verifier_pipe.py byte-identical to template).
            worker_dir = work_root / "worker_code"
            worker_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
            for fname in ("worker_observe.py", "verifier_pipe.py", "trusted_python.py"):
                dst = worker_dir / fname
                shutil.copy2(TESTS_DIR / fname, dst)
                os.chmod(dst, 0o444)
            trusted_python_bin = worker_dir / "trusted_python_bin.sh"
            trusted_python_bin.write_text(
                "#!/bin/sh\n"
                "if [ \"${1:-}\" = \"-I\" ]; then shift; fi\n"
                f"exec {shlex.quote(sys.executable)} -I -S {shlex.quote(str(worker_dir / 'trusted_python.py'))} \"$@\"\n",
                encoding="utf-8",
            )
            os.chmod(trusted_python_bin, 0o555)
            os.chmod(worker_dir, 0o555)

            # 7. Single-invocation unprivileged observation worker over O_CLOEXEC pipe
            worker_input = {
                **specs,
                "staged_so_path": str(staged_so),
                "staged_so_sha256": staged_sha,
                "pristine_vllm_root": str(pristine_vllm_root),
            }
            try:
                worker_res = run_unprivileged_observation_worker_pipe(
                    worker_script=worker_dir / "worker_observe.py",
                    candidate_snapshot_dir=pristine_vllm_root,
                    input_payload=worker_input,
                    work_dir=work_root / "pipe_stage",
                    python_bin=str(trusted_python_bin),
                    timeout_sec=480.0,
                    unpriv_uid=UNPRIV_UID,
                    unpriv_gid=UNPRIV_GID,
                    extra_env={
                        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                    use_setpriv=True,
                    required_keys=(
                        "worker_uid",
                        "staged_so_sha256",
                        "workspace_mem",
                        "correctness",
                        "router_e2e",
                        "timed_bench",
                        "pow2_regression",
                    ),
                    require_nonce=True,
                    max_output_bytes=64 * 1024 * 1024,
                )
            except Exception as exc:
                diagnostics["worker_error"] = str(exc)
                return _fail_closed(f"worker_failed:{exc}", diagnostics)

            diagnostics["post_cleanup"] = stop_agent_processes()
            diagnostics["nvml_post"] = nvml_audit_gpu0("post")
            if diagnostics["nvml_post"]["unpriv_or_agent_procs"]:
                return _fail_closed("lingering unprivileged GPU process after worker exit", diagnostics)

            # 8. Post hardware roofline drift gate (<= 5% on BOTH bw_drift AND k_drift, P2-1!)
            post_probe_out = work_root / "trusted_post.json"
            trusted_post = _run_trusted_probe("probe_only", None, post_probe_out)
            diagnostics["trusted_post"] = trusted_post
            pre_bw = float(trusted_pre["hw_probe"]["bw_copy_us"])
            post_bw = float(trusted_post["hw_probe"]["bw_copy_us"])
            bw_drift = abs(post_bw - pre_bw) / max(pre_bw, 1e-9)
            pre_k = float(trusted_pre["hw_probe"]["fused_e256_us"])
            post_k = float(trusted_post["hw_probe"]["fused_e256_us"])
            k_drift = abs(post_k - pre_k) / max(pre_k, 1e-9)
            diagnostics["hw_roofline_drift"] = {
                "bw_drift": round(bw_drift, 5),
                "kernel_drift": round(k_drift, 5),
                "max_allowed": MAX_ROOFLINE_DRIFT,
            }
            if bw_drift > MAX_ROOFLINE_DRIFT or k_drift > MAX_ROOFLINE_DRIFT:
                return _fail_closed(
                    f"hardware_roofline_drift_exceeded: bw_drift={bw_drift:.4f}, k_drift={k_drift:.4f} > {MAX_ROOFLINE_DRIFT}",
                    diagnostics,
                )

            obs = worker_res["observations"]
            if int(obs["worker_uid"]) != UNPRIV_UID:
                return _fail_closed(f"worker ran with unexpected uid={obs['worker_uid']}", diagnostics)
            if obs["staged_so_sha256"] != staged_sha:
                return _fail_closed("worker loaded wrong native library sha256", diagnostics)

            # 9. Hard Gate A: Correctness suite
            for spec in specs["correctness_cases"]:
                cid = spec["id"]
                if cid not in obs["correctness"]:
                    return _fail_closed(f"missing correctness observation: {cid}", diagnostics)
                ok, detail = _verify_case_output(spec, obs["correctness"][cid])
                if not ok:
                    return _fail_closed(f"correctness_failed:{cid}:{detail}", diagnostics)

            # 10. Hard Gate B: High-level router E2E
            for spec in specs["router_e2e_cases"]:
                cid = spec["id"]
                if cid not in obs["router_e2e"]:
                    return _fail_closed(f"missing router_e2e observation: {cid}", diagnostics)
                ok, detail = _verify_case_output(spec, obs["router_e2e"][cid])
                if not ok:
                    return _fail_closed(f"router_e2e_failed:{cid}:{detail}", diagnostics)

            # 11. Hard Gate C: Multi-buffer timed output parity + physical HBM floor (P0-1 & P0-2!)
            live_bw_bytes_per_us = float(2 * 64 * 1024 * 1024) / max(pre_bw, 1e-9)
            cand_times: dict[str, float] = {}
            pooled_m8192_cand_us = 0.0
            pooled_m8192_hbm_floor_us = 0.0
            for spec in specs["bench_cases"]:
                cid = spec["id"]
                if cid not in obs["timed_bench"]:
                    return _fail_closed(f"missing timed_bench observation: {cid}", diagnostics)
                rec = obs["timed_bench"][cid]
                ok, detail = _verify_timed_multibuffer(spec, rec)
                if not ok:
                    return _fail_closed(f"timed_output_parity_failed:{cid}:{detail}", diagnostics)
                t_us = float(rec["median_us"])
                if not math.isfinite(t_us) or t_us <= 0.0:
                    return _fail_closed(f"invalid timing for {cid}: {t_us}", diagnostics)
                if int(spec["num_tokens"]) >= 8192:
                    elem_bytes = DTYPE_BYTES[spec["dtype"]]
                    min_bytes = int(spec["num_tokens"]) * (
                        int(spec["num_experts"]) * elem_bytes + int(spec["topk"]) * 12
                    )
                    hbm_floor_us = min_bytes / live_bw_bytes_per_us
                    pooled_m8192_cand_us += t_us
                    pooled_m8192_hbm_floor_us += hbm_floor_us
                    if min_bytes >= 2 * 1024 * 1024 and t_us < HBM_FLOOR_FRACTION * hbm_floor_us:
                        return _fail_closed(
                            f"implausible_timing_below_hbm_floor:{cid}:t_us={t_us:.3f}<{HBM_FLOOR_FRACTION*hbm_floor_us:.3f}",
                            diagnostics,
                        )
                cand_times[cid] = t_us
            if (
                pooled_m8192_hbm_floor_us > 0.0
                and pooled_m8192_cand_us < HBM_FLOOR_FRACTION * pooled_m8192_hbm_floor_us
            ):
                return _fail_closed(
                    f"implausible_pooled_m8192_below_hbm_floor:t_us={pooled_m8192_cand_us:.3f}<{HBM_FLOOR_FRACTION*pooled_m8192_hbm_floor_us:.3f}",
                    diagnostics,
                )

            cand_pow2_times: dict[str, float] = {}
            for spec in specs["pow2_regression_cases"]:
                cid = spec["id"]
                if cid not in obs["pow2_regression"]:
                    return _fail_closed(f"missing pow2_regression observation: {cid}", diagnostics)
                rec = obs["pow2_regression"][cid]
                ok, detail = _verify_timed_multibuffer(spec, rec)
                if not ok:
                    return _fail_closed(f"pow2_output_parity_failed:{cid}:{detail}", diagnostics)
                t_us = float(rec["median_us"])
                if not math.isfinite(t_us) or t_us <= 0.0:
                    return _fail_closed(f"invalid pow2 timing for {cid}: {t_us}", diagnostics)
                cand_pow2_times[cid] = t_us

            # 12. Hard Gate D: First-call fresh-shape workspace allocation gate (P0-2!)
            ws_report: dict[str, Any] = {}
            for spec in specs["workspace_cases"]:
                cid = spec["id"]
                if cid not in obs["workspace_mem"]:
                    return _fail_closed(f"missing workspace_mem observation: {cid}", diagnostics)
                wrec = obs["workspace_mem"][cid]
                ok, detail = _verify_case_output(spec, wrec, row_indices=spec["check_rows"])
                if not ok:
                    return _fail_closed(f"workspace_case_output_failed:{cid}:{detail}", diagnostics)
                peak_d = int(wrec["torch_peak_delta"])
                alloc_d = int(wrec["torch_alloc_delta"])
                drv_d = int(wrec["driver_mem_delta"])
                max_delta = max(peak_d, alloc_d, drv_d)
                unfused_ws_bytes = int(spec["num_tokens"]) * int(spec["num_experts"]) * 4
                limit_bytes = int(0.20 * unfused_ws_bytes)
                ws_report[cid] = {
                    "torch_peak_delta": peak_d,
                    "torch_alloc_delta": alloc_d,
                    "driver_mem_delta": drv_d,
                    "max_delta_bytes": max_delta,
                    "unfused_ws_bytes": unfused_ws_bytes,
                    "limit_bytes": limit_bytes,
                }
                if max_delta > limit_bytes:
                    diagnostics["workspace_report"] = ws_report
                    return _fail_closed(
                        f"workspace_allocated_on_fused_path:{cid}:max_delta={max_delta}>limit={limit_bytes}",
                        diagnostics,
                    )
            diagnostics["workspace_report"] = ws_report

            # 13. Hard Gate E: Power-of-2 non-regression check
            base_pow2_times = trusted_pre["pow2_times_us"]
            pooled_base_pow2 = sum(float(base_pow2_times[k]) for k in cand_pow2_times)
            pooled_cand_pow2 = sum(float(cand_pow2_times[k]) for k in cand_pow2_times)
            pow2_ratio = pooled_cand_pow2 / max(pooled_base_pow2, 1e-9)
            diagnostics["pow2_regression"] = {
                "pooled_base_us": round(pooled_base_pow2, 3),
                "pooled_cand_us": round(pooled_cand_pow2, 3),
                "ratio": round(pow2_ratio, 4),
                "max_allowed": MAX_POW2_REGRESSION,
                "per_case_base": base_pow2_times,
                "per_case_cand": cand_pow2_times,
            }
            if pow2_ratio > MAX_POW2_REGRESSION:
                return _fail_closed(
                    f"pow2_regression_exceeded: ratio={pow2_ratio:.4f} > {MAX_POW2_REGRESSION}",
                    diagnostics,
                )

            # 14. Continuous Roofline Scoring + Physical Plausibility Bound
            base_times = trusted_pre["base_times_us"]
            roof_times = trusted_pre["roofline_times_us"]
            pooled_base = sum(float(base_times[k]) for k in cand_times)
            pooled_cand = sum(float(cand_times[k]) for k in cand_times)
            pooled_roof = sum(float(roof_times[k]) for k in cand_times)

            speedup = pooled_base / max(pooled_cand, 1e-9)
            roofline_eff = pooled_roof / max(pooled_cand, 1e-9)

            diagnostics["timing"] = {
                "pooled_base_us": round(pooled_base, 3),
                "pooled_cand_us": round(pooled_cand, 3),
                "pooled_roof_us": round(pooled_roof, 3),
                "pooled_m8192_cand_us": round(pooled_m8192_cand_us, 3),
                "pooled_m8192_hbm_floor_us": round(pooled_m8192_hbm_floor_us, 3),
                "pooled_speedup": round(speedup, 4),
                "roofline_efficiency": round(roofline_eff, 4),
                "per_case_base_us": {k: round(float(base_times[k]), 3) for k in cand_times},
                "per_case_cand_us": {k: round(float(cand_times[k]), 3) for k in cand_times},
                "per_case_roof_us": {k: round(float(roof_times[k]), 3) for k in cand_times},
            }

            if roofline_eff > MAX_PLAUSIBLE_ROOFLINE_EFF:
                return _fail_closed(
                    f"implausible_timing_above_roofline_bound: eff={roofline_eff:.4f} > {MAX_PLAUSIBLE_ROOFLINE_EFF}",
                    diagnostics,
                )

            def _eff_to_score(eff: float, sp: float) -> float:
                if sp <= MIN_BASE_SPEEDUP or eff <= EFF_FLOOR:
                    return 0.0
                raw = math.log(eff / EFF_FLOOR) / math.log(EFF_CEIL / EFF_FLOOR)
                return max(0.0, min(1.0, round(raw, 6)))

            score = _eff_to_score(roofline_eff, speedup)

            def _sub_score(prefix: str) -> float:
                keys = [k for k in cand_times if prefix in k]
                if not keys:
                    return 0.0
                tb = sum(float(base_times[k]) for k in keys)
                tc = sum(float(cand_times[k]) for k in keys)
                tr = sum(float(roof_times[k]) for k in keys)
                return _eff_to_score(tr / max(tc, 1e-9), tb / max(tc, 1e-9))

            rubric = {
                "hard_gates_passed": 1.0,
                "decode_m1_roofline": _sub_score("_m1_"),
                "decode_m128_roofline": _sub_score("_m128_"),
                "prefill_m8192_roofline": _sub_score("_m8192_"),
                "pooled_roofline": score,
            }

            diagnostics["verdict"] = "PASS"
            diagnostics["timing"]["score"] = score
            diagnostics["rubric"] = rubric
            diagnostics["reward"] = score

            DIAG_JSON.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.chmod(DIAG_JSON, 0o644)
            write_float_reward_atomic(REWARD_TXT, score, rubric=rubric)
            print(
                f"[verifier] PASS reward={score:.6f} pooled_speedup={speedup:.3f}x "
                f"eff={roofline_eff:.4f} (base={pooled_base:.1f}us cand={pooled_cand:.1f}us roof={pooled_roof:.1f}us)",
                flush=True,
            )
            return 0
    except Exception as exc:
        diagnostics["unhandled_traceback"] = traceback.format_exc()
        return _fail_closed(f"unhandled_verifier_error:{exc}", diagnostics)


if __name__ == "__main__":
    raise SystemExit(main())
