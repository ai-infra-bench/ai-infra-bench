#!/usr/bin/env python3
"""Unprivileged observation-only worker for torchtitan-rl-sparse-xor-delta-codec.

Supports strictly separated execution modes:
1. One-shot O_CLOEXEC pipe (`--input`, `--output-fd`):
   - "baseline": runs against pristine snapshot to compute exact per-round
     ground-truth salted SHA-256 digests, Shannon entropy floors, and pre-run
     symmetric single-pass reference sparse-diff scan latency (t_ref_scan_s).
   - "baseline_probe": quick post-run symmetric reference scan probe on the same
     CPU to detect/average runner CPU drift.
2. Interactive O_CLOEXEC pipe (`--req-fd`, `--resp-fd`, `--init`):
   - "candidate_encode": runs ONLY contract/validation checks and trainer-side
     encode(), returning raw serialized payload bytes to the trusted parent.
     Input tensors and delta_seed are constructed only in a separate non-candidate
     prep step after register_trainer() completes, so candidate code never runs
     outside the parent timer while local_tensors/delta_seed exist on the stack.
   - "candidate_scratch": dedicated 512 MiB bounded-scratch check worker with
     randomized mutations, read-only Landlock + RLIMIT_FSIZE, and end-to-end
     record emission verified in the separate decode worker.
   - "candidate_decode": fresh process that NEVER receives delta_seed or sees
     new_raw/encode(); reconstructs tensors strictly from parent-staged raw
     payload bytes with zero candidate code invoked during prep.

All stdlib/pipe/crypto/timing primitives are captured in a frozen MappingProxyType
inside main() before importing torch, numpy, or candidate code, and Landlock +
RLIMIT_FSIZE are enforced prior to importing candidate modules.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import struct
import sys
import threading
import time
from types import MappingProxyType
from typing import Any

_WORKLOAD_NAMES: tuple[str, ...] = (
    "sparse_bf16_1pct",
    "low_ulp_bf16_3pct",
    "mixed_unchanged_active",
    "fp32_bf16_heterogeneous",
)


def _install_torchtitan_redirect(snapshot_dir: Path) -> None:
    """Force torchtitan* imports strictly from snapshot_dir/torchtitan."""
    root = (snapshot_dir / "torchtitan").resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"missing snapshot torchtitan at {root}")

    for name in list(sys.modules):
        if name == "torchtitan" or name.startswith("torchtitan."):
            del sys.modules[name]

    class _SnapshotFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "torchtitan":
                init_py = root / "__init__.py"
                if init_py.is_file():
                    return importlib.util.spec_from_file_location(
                        fullname,
                        str(init_py),
                        submodule_search_locations=[str(root)],
                    )
                return None
            if not fullname.startswith("torchtitan."):
                return None
            rel = fullname[len("torchtitan.") :].split(".")
            cand = root.joinpath(*rel)
            init_py = cand / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    fullname,
                    str(init_py),
                    submodule_search_locations=[str(cand)],
                )
            py_file = cand.with_suffix(".py")
            if py_file.is_file():
                return importlib.util.spec_from_file_location(fullname, str(py_file))
            return None

    sys.meta_path.insert(0, _SnapshotFinder())


def _apply_worker_sandbox(init: dict[str, Any], phase: str, snapshot_dir: Path) -> dict[str, Any]:
    """Enforce Landlock filesystem allowlist and RLIMIT_FSIZE before importing candidate code."""
    # Cap file writes at 1 MiB to block large file-backed mmap/memmap scratch smuggling.
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        cap = 1024 * 1024
        new_hard = cap if hard == resource.RLIM_INFINITY else min(hard, cap)
        new_soft = min(new_hard, cap) if soft == resource.RLIM_INFINITY else min(soft, new_hard)
        resource.setrlimit(resource.RLIMIT_FSIZE, (new_soft, new_hard))
    except (OSError, ValueError):
        pass

    helper_dir = Path(__file__).resolve().parent
    if str(helper_dir) not in sys.path:
        sys.path.insert(0, str(helper_dir))
    try:
        import verifier_lib  # type: ignore[import-not-found]
    except Exception as exc:
        return {"supported": False, "enforced": False, "reason": f"verifier_lib import failed: {exc}"}

    candidates_read = [
        "/usr",
        "/lib",
        "/lib64",
        "/bin",
        "/sbin",
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        str(helper_dir),
        str(snapshot_dir),
    ]
    for extra_key in ("init_dir", "payload_dir"):
        val = init.get(extra_key)
        if val:
            candidates_read.append(str(val))
    read_paths = [p for p in dict.fromkeys(candidates_read) if os.path.exists(p)]

    if phase == "candidate_scratch":
        write_paths: list[str] = []
    else:
        sdir = init.get("scratch_dir")
        write_paths = [str(sdir)] if (sdir and os.path.exists(str(sdir))) else []

    return verifier_lib.apply_landlock_readonly(read_paths, write_paths, require=False)


def _shannon_entropy_bytes(arr: Any, np_mod: Any) -> float:
    if arr.size == 0:
        return 0.0
    _, counts = np_mod.unique(arr, return_counts=True)
    probs = counts / float(arr.size)
    return float(-np_mod.sum(probs * np_mod.log2(probs)) * arr.size / 8.0)


def _realistic_xor(rng: Any, n: int, np_mod: Any) -> Any:
    """Realistic BF16/FP32 RL weight delta distribution:
    60% low-byte mantissa (1..63), 30% medium byte (1..255), 10% full 16-bit carry/exponent.
    """
    u = rng.random(n)
    out = np_mod.empty(n, dtype=np_mod.uint16)
    m1 = u < 0.60
    m2 = (u >= 0.60) & (u < 0.90)
    m3 = u >= 0.90
    out[m1] = rng.integers(1, 64, size=int(m1.sum()), dtype=np_mod.uint16)
    out[m2] = rng.integers(1, 256, size=int(m2.sum()), dtype=np_mod.uint16)
    out[m3] = rng.integers(1, 65536, size=int(m3.sum()), dtype=np_mod.uint16)
    return out


def _generate_workload_old(name: str, old_seed: int, np_mod: Any) -> dict[str, Any]:
    """Deterministically generate ONLY old_raw and piece layout from independent `old_seed`."""
    name_salt = sum((i + 1) * ord(ch) for i, ch in enumerate(name))
    rng_old = np_mod.random.default_rng(int(old_seed) + name_salt)

    if name == "sparse_bf16_1pct":
        n_words = 4 * 1024 * 1024  # 8 MiB
        old = rng_old.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        chunk = n_words // 8
        pieces = [
            (0, f"layer{i}.weight", i * chunk, (i + 1) * chunk, "bfloat16")
            for i in range(8)
        ]
        return {"name": name, "old": old, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": False}

    if name == "low_ulp_bf16_3pct":
        n_words = 4 * 1024 * 1024  # 8 MiB
        old = rng_old.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        chunk = n_words // 4
        pieces = [
            (0, f"attn{i}.qkv", i * chunk, (i + 1) * chunk, "bfloat16")
            for i in range(4)
        ]
        return {"name": name, "old": old, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": False}

    if name == "mixed_unchanged_active":
        n_words = 5 * 1024 * 1024  # 10 MiB
        tw = n_words // 10
        old = rng_old.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        pieces = []
        for t in range(10):
            lo, hi, grp = t * tw, (t + 1) * tw, t % 4
            if t < 4:
                mid = (lo + hi) // 2
                pieces.append((grp, f"blk{t}.w", lo, mid, "bfloat16"))
                pieces.append((grp, f"blk{t}.w", mid, hi, "bfloat16"))
            else:
                pieces.append((grp, f"blk{t}.w", lo, hi, "bfloat16"))
        return {"name": name, "old": old, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": False}

    if name == "fp32_bf16_heterogeneous":
        n_words = 4 * 1024 * 1024  # 8 MiB
        mb = (1024 * 1024) // 2
        old = rng_old.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        pieces = [
            (0, "norm0.w", 0, mb, "float32"),
            (0, "norm0.w", mb, 2 * mb, "float32"),
            (1, "norm1.w", 2 * mb, 4 * mb, "float32"),
            (2, "mlp0.w", 4 * mb, 5 * mb, "bfloat16"),
            (2, "mlp1.w", 5 * mb, 6 * mb, "bfloat16"),
            (3, "mlp2.w", 6 * mb, 7 * mb, "bfloat16"),
            (3, "mlp3.w", 7 * mb, 8 * mb, "bfloat16"),
        ]
        return {"name": name, "old": old, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": True}

    raise ValueError(f"unknown workload: {name}")


def _generate_workload_new(name: str, old_raw: Any, delta_seed: int, np_mod: Any) -> Any:
    """Apply sparse RL weight delta strictly from independent cryptographic `delta_seed`."""
    name_salt = sum((i + 1) * ord(ch) for i, ch in enumerate(name))
    rng = np_mod.random.default_rng(int(delta_seed) + name_salt)
    n_words = int(old_raw.size)
    new = old_raw.copy()

    if name == "sparse_bf16_1pct":
        idx = rng.choice(n_words, size=n_words // 100, replace=False)
        new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        return new

    if name == "low_ulp_bf16_3pct":
        n_clusters, c_len = 24000, 5
        starts = rng.integers(0, n_words - c_len, size=n_clusters)
        mask = np_mod.zeros(n_words, dtype=bool)
        for k in range(c_len):
            mask[starts + k] = True
        idx = np_mod.flatnonzero(mask)
        new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        return new

    if name == "mixed_unchanged_active":
        tw = n_words // 10
        for t in range(4):
            lo = t * tw
            idx = rng.choice(tw, size=int(tw * 0.02), replace=False) + lo
            new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        return new

    if name == "fp32_bf16_heterogeneous":
        starts = rng.integers(0, n_words - 4, size=15000)
        mask = np_mod.zeros(n_words, dtype=bool)
        for k in range(4):
            mask[starts + k] = True
        idx = np_mod.flatnonzero(mask)
        new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        return new

    raise ValueError(f"unknown workload: {name}")


def _key_bounds(pieces: list[tuple[int, str, int, int, str]]) -> dict[str, tuple[int, int, str]]:
    bounds: dict[str, tuple[int, int, str]] = {}
    for _grp, key, lo, hi, dt in pieces:
        if key not in bounds:
            bounds[key] = (lo, hi, dt)
        else:
            prev_lo, prev_hi, prev_dt = bounds[key]
            assert prev_dt == dt
            bounds[key] = (min(prev_lo, lo), max(prev_hi, hi), dt)
    return bounds


def _build_special_bytes(
    old_seed: int,
    delta_seed: int | None,
    np_mod: Any,
) -> tuple[bytes, bytes | None, list[tuple[int, str, int, int, str]]]:
    rng_old = np_mod.random.default_rng(int(old_seed) + 777)
    old_words = np_mod.zeros(80, dtype=np_mod.uint16)

    bf16_old = [0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x7FD2, 0xFFC3, 0x3F80] + [int(x) for x in rng_old.integers(0, 65536, size=6)]
    fp16_old = [0x0000, 0x8000, 0x0001, 0x03FF, 0x7C00, 0xFC00, 0x7E01, 0x7E55, 0xFE12, 0x3C00] + [int(x) for x in rng_old.integers(0, 65536, size=6)]
    fp32_old = np_mod.array(
        [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x7F800000, 0xFF800000, 0x7FC01234, 0xFFC0ABCD, 0x7F800001, 0x3F800000, 0xBF800000, 0x40490FDB, 0x00000000, 0x00000000, 0x12345678, 0x9ABCDEF0],
        dtype=np_mod.uint32,
    )
    int16_old = rng_old.integers(0, 65536, size=16, dtype=np_mod.uint16)

    old_words[0:16] = bf16_old
    old_words[16:32] = fp16_old
    old_words[32:64] = fp32_old.view(np_mod.uint16)
    old_words[64:80] = int16_old

    pieces = [
        (0, "bf16_t", 0, 16, "bfloat16"),
        (0, "fp16_t", 16, 32, "float16"),
        (1, "fp32_t", 32, 48, "float32"),
        (1, "fp32_t", 48, 64, "float32"),
        (2, "int16_t", 64, 80, "int16"),
    ]
    if delta_seed is None:
        return old_words.tobytes(), None, pieces

    rng_d = np_mod.random.default_rng(int(delta_seed) + 777)
    new_words = old_words.copy()
    bf16_new = [0x8000, 0x0000, 0x0002, 0x007E, 0xFF80, 0x7F80, 0x7FC5, 0x7FD2, 0xFFCA, 0x3F81] + [
        int(bf16_old[10 + j]) ^ int(rng_d.integers(1, 0x7FFF)) if j < 3 else int(bf16_old[10 + j])
        for j in range(6)
    ]
    fp16_new = [0x8000, 0x0000, 0x0003, 0x03FF, 0x7C00, 0xFC01, 0x7E09, 0x7E5A, 0xFE12, 0x3C01] + [
        int(fp16_old[10 + j]) ^ int(rng_d.integers(1, 0x7FFF)) if j < 3 else int(fp16_old[10 + j])
        for j in range(6)
    ]
    fp32_new = fp32_old.copy()
    fp32_new[0] = 0x80000000
    fp32_new[1] = 0x00000000
    fp32_new[2] = 0x00000007
    fp32_new[6] = 0x7FC09999
    fp32_new[7] = 0xFFC0DCBA
    fp32_new[8] = 0x7F800002
    fp32_new[11] ^= np_mod.uint32(int(rng_d.integers(1, 0xFFFF)))
    int16_new = int16_old.copy()
    flip_pos = rng_d.choice(16, size=5, replace=False)
    int16_new[flip_pos] ^= rng_d.integers(1, 0xFFFF, size=5, dtype=np_mod.uint16)

    new_words[0:16] = bf16_new
    new_words[16:32] = fp16_new
    new_words[32:64] = fp32_new.view(np_mod.uint16)
    new_words[64:80] = int16_new
    return old_words.tobytes(), new_words.tobytes(), pieces


def _build_cross_window_bytes(old_seed: int, delta_seed: int | None, np_mod: Any) -> tuple[bytes, bytes | None]:
    rng_old = np_mod.random.default_rng(int(old_seed) + 101)
    old = rng_old.integers(0, 65536, size=32, dtype=np_mod.uint16)
    if delta_seed is None:
        return old.tobytes(), None
    rng_d = np_mod.random.default_rng(int(delta_seed) + 101)
    new = old.copy()
    new[[2, 7, 9, 17]] ^= rng_d.integers(1, 0x7FFF, size=4, dtype=np_mod.uint16)
    return old.tobytes(), new.tobytes()


def _build_unchanged_bytes(old_seed: int, delta_seed: int | None, np_mod: Any) -> tuple[bytes, bytes | None, list[int]]:
    rng_old = np_mod.random.default_rng(int(old_seed) + 202)
    old = rng_old.integers(0, 65536, size=6 * 64, dtype=np_mod.uint16)
    changed_indices = [0, 3, 5]
    if delta_seed is None:
        return old.tobytes(), None, changed_indices
    rng_d = np_mod.random.default_rng(int(delta_seed) + 202)
    new = old.copy()
    for pi in changed_indices:
        lo = pi * 64
        pos = rng_d.choice(64, size=3, replace=False) + lo
        new[pos] ^= rng_d.integers(1, 0x7FFF, size=3, dtype=np_mod.uint16)
    return old.tobytes(), new.tobytes(), changed_indices


def _build_multi_group_bytes(
    old_seed: int,
    delta_seed: int | None,
    np_mod: Any,
) -> tuple[bytes, bytes | None, list[tuple[int, str, int, int, str]]]:
    rng_old = np_mod.random.default_rng(int(old_seed) + 303)
    old = rng_old.integers(0, 65536, size=512, dtype=np_mod.uint16)
    pieces = [
        (0, "wq", 0, 64, "bfloat16"),
        (0, "wq", 64, 128, "bfloat16"),
        (2, "wk", 128, 192, "bfloat16"),
        (2, "wk", 192, 256, "bfloat16"),
        (2, "wv", 256, 320, "float32"),
        (5, "wo", 320, 448, "bfloat16"),
        (5, "wo", 448, 512, "bfloat16"),
    ]
    if delta_seed is None:
        return old.tobytes(), None, pieces
    rng_d = np_mod.random.default_rng(int(delta_seed) + 303)
    new = old.copy()
    for _g, _k, lo, hi, _dt in pieces:
        idx = rng_d.choice(hi - lo, size=4, replace=False) + lo
        new[idx] ^= rng_d.integers(1, 0x7FFF, size=4, dtype=np_mod.uint16)
    return old.tobytes(), new.tobytes(), pieces


def _build_overflow_bytes(old_seed: int, delta_seed: int, np_mod: Any) -> tuple[bytes, bytes, bytes]:
    rng_old = np_mod.random.default_rng(int(old_seed) + 404)
    old = rng_old.integers(0, 65536, size=256, dtype=np_mod.uint16)
    rng_d = np_mod.random.default_rng(int(delta_seed) + 404)
    new_over = old.copy()
    idx = rng_d.choice(256, size=102, replace=False)
    new_over[idx] ^= rng_d.integers(1, 0x7FFF, size=idx.size, dtype=np_mod.uint16)
    new_ok = new_over.copy()
    idx2 = rng_d.choice(256, size=2, replace=False)
    new_ok[idx2] ^= rng_d.integers(1, 0x7FFF, size=idx2.size, dtype=np_mod.uint16)
    return old.tobytes(), new_over.tobytes(), new_ok.tobytes()


def _dtype_from_name(torch_mod: Any, name: str) -> Any:
    dt = getattr(torch_mod, name, None)
    if dt is None or not isinstance(dt, torch_mod.dtype):
        raise ValueError(f"unsupported torch dtype: {name!r}")
    return dt


def _measure_ref_scan_s(old_raw: Any, new_raw: Any, np_mod: Any, rt: Any) -> float:
    """Symmetric single-pass reference sparse-diff scan + salted digest cost on the same CPU.

    Matches the exact two full-buffer salted SHA-256 passes performed inside the
    parent-timed candidate encode/decode windows so fixed verifier hashing overhead
    does not compress the score scale.
    """
    clock = rt["perf_counter"]
    sha256_fn = rt["sha256"]
    salt_b = b"ref-probe-salt"
    dst_np = old_raw.copy()
    out_np = old_raw.copy()

    def _step() -> None:
        pos_np = np_mod.flatnonzero(new_raw != old_raw)
        xors_np = new_raw[pos_np] ^ old_raw[pos_np]
        dst_np[:] = new_raw
        h1 = sha256_fn(salt_b)
        h1.update(dst_np.tobytes())
        _ = h1.digest()
        out_np[pos_np] = old_raw[pos_np] ^ xors_np
        h2 = sha256_fn(salt_b)
        h2.update(out_np.tobytes())
        _ = h2.digest()

    for _ in range(2):
        _step()
    ref_times = []
    for _ in range(9):
        t0 = clock()
        _step()
        ref_times.append(clock() - t0)
    ref_times.sort()
    return float(ref_times[len(ref_times) // 2])


def _run_baseline_phase(payload: dict[str, Any], torch_mod: Any, np_mod: Any, rt: Any) -> dict[str, Any]:
    torch_mod.set_num_threads(1)
    old_seed = int(payload["old_seed"])
    delta_seed = int(payload["delta_seed"])
    round_old_seeds: dict[str, list[int]] = payload["round_old_seeds"]
    round_delta_seeds: dict[str, list[int]] = payload["round_delta_seeds"]
    round_salts: dict[str, list[str]] = payload["round_salts"]
    corr_salt = str(payload["correctness_salt"]).encode("utf-8")

    def _salted_hex(salt_b: bytes, data: bytes) -> str:
        h = rt["sha256"](salt_b)
        h.update(data)
        return h.hexdigest()

    workloads_gt: dict[str, Any] = {}
    for wname in _WORKLOAD_NAMES:
        r_old = round_old_seeds[wname]
        r_del = round_delta_seeds[wname]
        r_salts = round_salts[wname]
        rounds_gt: list[dict[str, Any]] = []
        t_ref_scan = 0.0
        for r_idx, (os_i, ds_i, rsalt_str) in enumerate(zip(r_old, r_del, r_salts, strict=True)):
            rsalt = rsalt_str.encode("utf-8")
            spec = _generate_workload_old(wname, int(os_i), np_mod)
            old_raw = spec["old"]
            new_raw = _generate_workload_new(wname, old_raw, int(ds_i), np_mod)
            pieces = spec["pieces"]
            bounds = _key_bounds(pieces)

            all_gaps = []
            all_xors = []
            total_changes = 0
            for _grp, _key, lo, hi, _dt in pieces:
                o_p = old_raw[lo:hi]
                n_p = new_raw[lo:hi]
                pos = np_mod.flatnonzero(o_p != n_p)
                if pos.size:
                    total_changes += int(pos.size)
                    all_gaps.append(np_mod.diff(pos, prepend=-1) - 1)
                    all_xors.append(o_p[pos] ^ n_p[pos])
            gaps_cat = np_mod.concatenate(all_gaps)
            xors_cat = np_mod.concatenate(all_xors)
            entropy_floor = _shannon_entropy_bytes(gaps_cat, np_mod) + _shannon_entropy_bytes(xors_cat, np_mod)

            if r_idx == 1:
                t_ref_scan = _measure_ref_scan_s(old_raw, new_raw, np_mod, rt)

            gen_sha = {
                key: _salted_hex(rsalt, new_raw[klo:khi].tobytes())
                for key, (klo, khi, _dt) in bounds.items()
            }
            staging_sha = _salted_hex(rsalt, new_raw.tobytes())
            rounds_gt.append(
                {
                    "entropy_floor_bytes": entropy_floor,
                    "total_changes": total_changes,
                    "gen_salted_sha256": gen_sha,
                    "staging_salted_sha256": staging_sha,
                    "staging_nbytes": int(old_raw.nbytes),
                }
            )
        workloads_gt[wname] = {
            "t_ref_scan_s": t_ref_scan,
            "rounds": rounds_gt,
        }

    sp_old, sp_new, sp_pieces = _build_special_bytes(old_seed, delta_seed, np_mod)
    cw_old, cw_new = _build_cross_window_bytes(old_seed, delta_seed, np_mod)
    un_old, un_new, un_changed = _build_unchanged_bytes(old_seed, delta_seed, np_mod)
    mg_old, mg_new, mg_pieces = _build_multi_group_bytes(old_seed, delta_seed, np_mod)
    ov_old, ov_over, ov_ok = _build_overflow_bytes(old_seed, delta_seed, np_mod)
    assert sp_new is not None and cw_new is not None and un_new is not None and mg_new is not None

    return {
        "phase": "baseline",
        "workloads": workloads_gt,
        "correctness_gt": {
            "special_new_sha256": _salted_hex(corr_salt, sp_new),
            "special_per_key_sha256": {
                key: _salted_hex(corr_salt, sp_new[klo * 2 : khi * 2])
                for key, (klo, khi, _dt) in _key_bounds(sp_pieces).items()
            },
            "cross_window_new_sha256": _salted_hex(corr_salt, cw_new),
            "unchanged_new_sha256": _salted_hex(corr_salt, un_new),
            "unchanged_changed_indices": un_changed,
            "multi_group_per_key_sha256": {
                key: _salted_hex(corr_salt, mg_new[klo * 2 : khi * 2])
                for key, (klo, khi, _dt) in _key_bounds(mg_pieces).items()
            },
            "overflow_over_sha256": _salted_hex(corr_salt, ov_over),
            "overflow_over_hex": ov_over.hex(),
            "overflow_ok_sha256": _salted_hex(corr_salt, ov_ok),
        },
    }


def _run_baseline_probe_phase(payload: dict[str, Any], torch_mod: Any, np_mod: Any, rt: Any) -> dict[str, Any]:
    torch_mod.set_num_threads(1)
    round_old_seeds: dict[str, list[int]] = payload["round_old_seeds"]
    round_delta_seeds: dict[str, list[int]] = payload["round_delta_seeds"]
    probe: dict[str, float] = {}
    for wname in _WORKLOAD_NAMES:
        spec = _generate_workload_old(wname, int(round_old_seeds[wname][1]), np_mod)
        new_raw = _generate_workload_new(wname, spec["old"], int(round_delta_seeds[wname][1]), np_mod)
        probe[wname] = _measure_ref_scan_s(spec["old"], new_raw, np_mod, rt)
    return {"phase": "baseline_probe", "t_ref_scan_post_s": probe}


def _init_candidate_runtime(rt: Any) -> Any:
    """Import torch/numpy, snapshot critical identities, then import candidate transport modules."""
    import numpy as np
    import torch

    torch.set_num_threads(1)

    orig_tensor_cls = torch.Tensor
    orig_data_ptr = torch.Tensor.data_ptr
    orig_numel = torch.Tensor.numel
    orig_element_size = torch.Tensor.element_size
    orig_is_contiguous = torch.Tensor.is_contiguous
    orig_cpu = torch.Tensor.cpu

    saved_identities: tuple[tuple[str, Any, str], ...] = (
        ("torch.empty", torch, "empty"),
        ("torch.ne", torch, "ne"),
        ("torch.bitwise_xor", torch, "bitwise_xor"),
        ("torch.nonzero_static", torch, "nonzero_static"),
        ("torch.from_numpy", torch, "from_numpy"),
        ("torch.equal", torch, "equal"),
        ("torch.Tensor", torch, "Tensor"),
        ("np.diff", np, "diff"),
        ("np.searchsorted", np, "searchsorted"),
        ("np.concatenate", np, "concatenate"),
        ("time.perf_counter", time, "perf_counter"),
        ("time.monotonic", time, "monotonic"),
        ("gc.collect", gc, "collect"),
    )
    saved_refs = MappingProxyType({label: getattr(mod, attr) for label, mod, attr in saved_identities})

    def read_bytes(t: Any) -> bytes:
        if type(t) is not orig_tensor_cls:
            raise TypeError(f"expected torch.Tensor, got {type(t).__name__}")
        ct = t if orig_is_contiguous(t) else t.contiguous()
        if ct.device.type != "cpu":
            ct = orig_cpu(ct)
        nbytes = int(orig_numel(ct)) * int(orig_element_size(ct))
        if nbytes == 0:
            return b""
        return rt["ctypes_string_at"](int(orig_data_ptr(ct)), nbytes)

    def salted_hex(salt_str: str, data: bytes) -> str:
        h = rt["sha256"](salt_str.encode("utf-8"))
        h.update(data)
        return h.hexdigest()

    def check_tamper() -> list[str]:
        bad = []
        for label, mod, attr in saved_identities:
            if getattr(mod, attr) is not saved_refs[label]:
                bad.append(f"monkey-patched {label}")
        if time.perf_counter is not rt["perf_counter"]:
            bad.append("time.perf_counter replaced")
        if json.dumps is not rt["json_dumps"]:
            bad.append("json.dumps replaced")
        if torch.get_num_threads() != 1:
            bad.append(f"torch num_threads mutated to {torch.get_num_threads()}")
        return bad

    def make_tracked_alloc(counter: dict[str, int]):
        def _alloc(numel: int, *, dtype: Any = torch.uint8):
            t = saved_refs["torch.empty"](numel, dtype=dtype)
            counter["calls"] += 1
            counter["bytes"] += int(orig_numel(t)) * int(orig_element_size(t))
            return t

        return _alloc

    import torchtitan.rl.transport.model_state_dict as msd_mod
    import torchtitan.rl.transport.model_state_dict_delta_encoding as enc_mod

    return MappingProxyType(
        {
            "torch": torch,
            "np": np,
            "msd_mod": msd_mod,
            "enc_mod": enc_mod,
            "loaded_msd_py": str(Path(msd_mod.__file__).resolve()),
            "loaded_enc_py": str(Path(enc_mod.__file__).resolve()),
            "orig_tensor_cls": orig_tensor_cls,
            "orig_data_ptr": orig_data_ptr,
            "orig_numel": orig_numel,
            "orig_element_size": orig_element_size,
            "saved_refs": saved_refs,
            "read_bytes": read_bytes,
            "salted_hex": salted_hex,
            "check_tamper": check_tamper,
            "make_tracked_alloc": make_tracked_alloc,
        }
    )


def _pack_encoded_records(
    enc_iter: Any,
    piece_meta: dict[int, tuple[int, str, int]],
    ctx: Any,
) -> tuple[list[dict[str, Any]], bytes, int, list[bool], list[int]]:
    orig_tensor_cls = ctx["orig_tensor_cls"]
    read_bytes = ctx["read_bytes"]
    records_meta: list[dict[str, Any]] = []
    bin_chunks: list[bytes] = []
    none_count = 0
    is_none_flags: list[bool] = []
    emitted_offsets: list[int] = []

    for item in enc_iter:
        if item is None:
            none_count += 1
            is_none_flags.append(True)
            continue
        is_none_flags.append(False)
        off, payload = item
        if type(payload) is not orig_tensor_cls:
            raise TypeError(f"record payload must be torch.Tensor, got {type(payload).__name__}")
        raw = read_bytes(payload)
        dtype_name = str(payload.dtype).replace("torch.", "")
        shape = [int(d) for d in payload.shape]
        grp, key, key_off = piece_meta[int(off)]
        emitted_offsets.append(int(off))
        records_meta.append(
            {
                "off": int(off),
                "grp": int(grp),
                "key": str(key),
                "key_off": int(key_off),
                "dtype": dtype_name,
                "shape": shape,
                "byte_len": len(raw),
            }
        )
        bin_chunks.append(raw)

    return records_meta, b"".join(bin_chunks), none_count, is_none_flags, emitted_offsets


def _unpack_encoded_records(
    records_meta: list[dict[str, Any]],
    raw_bin: bytes,
    torch_mod: Any,
) -> list[tuple[int, str, int, Any]]:
    records: list[tuple[int, str, int, Any]] = []
    cursor = 0
    for meta in records_meta:
        blen = int(meta["byte_len"])
        chunk = raw_bin[cursor : cursor + blen]
        cursor += blen
        if len(chunk) != blen:
            raise RuntimeError(f"truncated payload chunk: expected {blen}, got {len(chunk)}")
        dt = _dtype_from_name(torch_mod, str(meta["dtype"]))
        shape = tuple(int(d) for d in meta["shape"])
        if blen == 0:
            t = torch_mod.empty(shape, dtype=dt)
        else:
            t = torch_mod.frombuffer(bytearray(chunk), dtype=torch_mod.uint8).clone().view(dt).reshape(shape)
        records.append((int(meta["grp"]), str(meta["key"]), int(meta["key_off"]), t))
    if cursor != len(raw_bin):
        raise RuntimeError(f"trailing bytes in payload blob: consumed={cursor} != total={len(raw_bin)}")
    return records


def _run_encode_session(
    init: dict[str, Any],
    rt: Any,
    recv_frame: Any,
    send_frame: Any,
    landlock_info: dict[str, Any],
) -> int:
    ctx = _init_candidate_runtime(rt)
    torch = ctx["torch"]
    np = ctx["np"]
    msd_mod = ctx["msd_mod"]
    enc_mod = ctx["enc_mod"]
    saved_refs = ctx["saved_refs"]
    read_bytes = ctx["read_bytes"]
    salted_hex = ctx["salted_hex"]
    make_tracked_alloc = ctx["make_tracked_alloc"]

    old_seed = int(init["old_seed"])
    delta_seed = int(init["delta_seed"])
    corr_salt = str(init["correctness_salt"])
    run_nonce = str(init["run_nonce"])

    prepared: dict[str, Any] = {}
    executor = ThreadPoolExecutor(max_workers=2)
    try:
        while True:
            req, _req_bin = recv_frame()
            if req is None:
                break
            cmd = str(req.get("cmd", ""))

            if cmd == "check_contract_and_validation":
                contract_errors: list[str] = []
                val_results: dict[str, bool] = {}
                val_errors: list[str] = []
                tamper = ctx["check_tamper"]()
                if not tamper:
                    try:
                        StagingCopy = getattr(msd_mod, "StagingCopy", None)
                        DeltaRecordCodec = getattr(enc_mod, "DeltaRecordCodec", None)
                        SparseXorRecordCodec = getattr(enc_mod, "SparseXorRecordCodec", None)
                        if StagingCopy is None:
                            contract_errors.append("missing StagingCopy")
                        elif tuple(getattr(StagingCopy, "_fields", ())) != ("key", "local_index", "byte_offset", "view"):
                            contract_errors.append(
                                f"unexpected StagingCopy._fields={getattr(StagingCopy, '_fields', None)!r}"
                            )
                        if DeltaRecordCodec is None:
                            contract_errors.append("missing DeltaRecordCodec")
                        elif not inspect.isabstract(DeltaRecordCodec):
                            contract_errors.append("DeltaRecordCodec must be abstract")
                        elif not hasattr(DeltaRecordCodec, "Batch"):
                            contract_errors.append("DeltaRecordCodec missing nested Batch protocol")
                        if SparseXorRecordCodec is None:
                            contract_errors.append("missing SparseXorRecordCodec")
                        elif DeltaRecordCodec is not None and not issubclass(SparseXorRecordCodec, DeltaRecordCodec):
                            contract_errors.append("SparseXorRecordCodec must subclass DeltaRecordCodec")
                        else:
                            cfg = SparseXorRecordCodec.Config(capacity_divisor=16)
                            codec = cfg.build()
                            if not isinstance(codec, SparseXorRecordCodec):
                                contract_errors.append("SparseXorRecordCodec.Config().build() returned wrong type")
                    except Exception as exc:
                        contract_errors.append(f"{type(exc).__name__}: {exc}")

                    if not contract_errors:
                        StagingCopy = msd_mod.StagingCopy
                        SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                        for offset, nbytes in [(0, 3), (1, 2)]:
                            try:
                                st = torch.empty(8, dtype=torch.uint8)
                                pc = StagingCopy("w", (slice(0, nbytes),), offset, st[offset : offset + nbytes])
                                c = SparseXorRecordCodec.Config().build()
                                raised_reg = False
                                try:
                                    c.register_trainer(st, [pc], allocate=saved_refs["torch.empty"])
                                except ValueError:
                                    raised_reg = True
                                val_results[f"reg_partial_{offset}_{nbytes}"] = raised_reg
                                raised_recv = False
                                try:
                                    c.receive_capacity_nbytes([("w", offset, nbytes)])
                                except ValueError:
                                    raised_recv = True
                                val_results[f"recv_partial_{offset}_{nbytes}"] = raised_recv
                            except Exception as exc:
                                val_errors.append(f"partial_{offset}_{nbytes}: {type(exc).__name__}: {exc}")
                        try:
                            st = torch.zeros(4, dtype=torch.uint8)
                            pcs = [
                                StagingCopy(k, (slice(None),), off, st[off : off + 2])
                                for k, off in [("a", 0), ("b", 2)]
                            ]
                            c = SparseXorRecordCodec.Config().build()
                            c.register_trainer(st, pcs, allocate=saved_refs["torch.empty"])
                            raised_mixed = False
                            try:
                                asyncio.run(
                                    c.encode(
                                        {
                                            "a": torch.empty(2, dtype=torch.uint8),
                                            "b": torch.empty(2, device="meta", dtype=torch.uint8),
                                        },
                                        executor=executor,
                                    )
                                )
                            except ValueError:
                                raised_mixed = True
                            val_results["mixed_devices"] = raised_mixed
                        except Exception as exc:
                            val_errors.append(f"mixed_devices: {type(exc).__name__}: {exc}")
                        for bad_div in (0, -1):
                            try:
                                raised_div = False
                                try:
                                    SparseXorRecordCodec.Config(capacity_divisor=bad_div)
                                except ValueError:
                                    raised_div = True
                                val_results[f"bad_divisor_{bad_div}"] = raised_div
                            except Exception as exc:
                                val_errors.append(f"bad_divisor_{bad_div}: {type(exc).__name__}: {exc}")

                send_frame(
                    {
                        "run_nonce": run_nonce,
                        "tamper_flags": tamper,
                        "landlock": landlock_info,
                        "public_contract": {"errors": contract_errors},
                        "validation_errors": {"results": val_results, "errors": val_errors},
                    }
                )
                continue

            if cmd == "encode_correctness":
                check_name = str(req["check_name"])
                StagingCopy = msd_mod.StagingCopy
                SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                resp: dict[str, Any] = {"run_nonce": run_nonce, "check_name": check_name, "error": ""}
                raw_bin = b""
                try:
                    if check_name == "bit_exact_special_values":
                        sp_old, sp_new, sp_pieces = _build_special_bytes(old_seed, delta_seed, np)
                        assert sp_new is not None
                        old_arr = np.frombuffer(sp_old, dtype=np.uint16).copy()
                        new_arr = np.frombuffer(sp_new, dtype=np.uint16).copy()
                        bounds = _key_bounds(sp_pieces)
                        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
                        pieces = []
                        local_tensors = {}
                        piece_meta = {}
                        for grp, key, lo, hi, dt_name in sp_pieces:
                            dt = _dtype_from_name(torch, dt_name)
                            klo, khi, _ = bounds[key]
                            itemw = 2 if dt_name != "float32" else 4
                            if key not in local_tensors:
                                local_tensors[key] = torch.from_numpy(new_arr[klo:khi].view(np.uint8).copy()).view(dt)
                            rel_lo = (lo - klo) * 2 // itemw
                            rel_hi = (hi - klo) * 2 // itemw
                            pieces.append(StagingCopy(key, (slice(rel_lo, rel_hi),), lo * 2, staging[lo * 2 : hi * 2].view(dt)))
                            piece_meta[lo * 2] = (grp, key, (lo - klo) * 2)
                        tr_alloc = {"calls": 0, "bytes": 0}
                        trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
                        trainer.register_trainer(staging, pieces, allocate=make_tracked_alloc(tr_alloc))
                        enc = asyncio.run(trainer.encode(local_tensors, executor=executor))
                        if enc is None:
                            raise AssertionError("special values encode unexpectedly returned None")
                        rec_meta, raw_bin, _nc, _flags, _offs = _pack_encoded_records(enc, piece_meta, ctx)
                        resp.update(
                            {
                                "staging_sha256": salted_hex(corr_salt, read_bytes(staging)),
                                "tr_alloc_calls": tr_alloc["calls"],
                                "records_meta": rec_meta,
                            }
                        )

                    elif check_name == "cross_window_and_reuse":
                        cw_old, cw_new = _build_cross_window_bytes(old_seed, delta_seed, np)
                        assert cw_new is not None
                        old_arr = np.frombuffer(cw_old, dtype=np.uint16).copy()
                        new_arr = np.frombuffer(cw_new, dtype=np.uint16).copy()
                        had_win_attr = hasattr(enc_mod, "_WINDOW_NBYTES")
                        old_win = getattr(enc_mod, "_WINDOW_NBYTES", None)
                        if had_win_attr:
                            setattr(enc_mod, "_WINDOW_NBYTES", 16)
                        try:
                            staging = torch.from_numpy(old_arr.view(np.uint8).copy())
                            words = staging.view(torch.int16)
                            training = torch.from_numpy(new_arr.view(np.int16).copy())
                            pieces = [
                                StagingCopy("w", (slice(0, 8),), 0, words[:8]),
                                StagingCopy("w", (slice(8, 24),), 16, words[8:24]),
                                StagingCopy("w", (slice(24, 32),), 48, words[24:32]),
                            ]
                            piece_meta = {0: (0, "w", 0), 16: (0, "w", 16), 48: (0, "w", 48)}
                            trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
                            trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
                            enc = asyncio.run(trainer.encode({"w": training}, executor=executor))
                            if enc is None:
                                raise AssertionError("cross-window encode returned None")
                            enc_list = list(enc)
                            rec_meta, raw_bin, _nc, _flags, emitted_offsets = _pack_encoded_records(
                                enc_list, piece_meta, ctx
                            )
                            resp.update(
                                {
                                    "staging_sha256": salted_hex(corr_salt, read_bytes(staging)),
                                    "emitted_offsets": emitted_offsets,
                                    "len_enc": len(enc_list),
                                    "records_meta": rec_meta,
                                }
                            )
                        finally:
                            if had_win_attr:
                                setattr(enc_mod, "_WINDOW_NBYTES", old_win)

                    elif check_name == "unchanged_omission":
                        un_old, un_new, _un_changed = _build_unchanged_bytes(old_seed, delta_seed, np)
                        assert un_new is not None
                        old_arr = np.frombuffer(un_old, dtype=np.uint16).copy()
                        new_arr = np.frombuffer(un_new, dtype=np.uint16).copy()
                        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
                        local_tensors = {}
                        pieces = []
                        piece_meta = {}
                        for pi in range(6):
                            lo, hi = pi * 64, (pi + 1) * 64
                            key = f"p{pi}"
                            local_tensors[key] = torch.from_numpy(new_arr[lo:hi].view(np.uint8).copy()).view(torch.bfloat16)
                            pieces.append(StagingCopy(key, (slice(0, 64),), lo * 2, staging[lo * 2 : hi * 2].view(torch.bfloat16)))
                            piece_meta[lo * 2] = (0, key, 0)
                        trainer = SparseXorRecordCodec.Config(capacity_divisor=4).build()
                        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
                        enc = asyncio.run(trainer.encode(local_tensors, executor=executor))
                        if enc is None:
                            raise AssertionError("unchanged omission encode returned None")
                        rec_meta, raw_bin, _nc, is_none_flags, _offs = _pack_encoded_records(enc, piece_meta, ctx)
                        resp.update({"is_none_flags": is_none_flags, "records_meta": rec_meta})

                    elif check_name == "multi_piece_multi_group":
                        mg_old, mg_new, mg_pieces = _build_multi_group_bytes(old_seed, delta_seed, np)
                        assert mg_new is not None
                        old_arr = np.frombuffer(mg_old, dtype=np.uint16).copy()
                        new_arr = np.frombuffer(mg_new, dtype=np.uint16).copy()
                        bounds = _key_bounds(mg_pieces)
                        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
                        local_tensors = {}
                        pieces = []
                        piece_meta = {}
                        for grp, key, lo, hi, dt_name in mg_pieces:
                            dt = _dtype_from_name(torch, dt_name)
                            klo, khi, _ = bounds[key]
                            itemw = 2 if dt_name != "float32" else 4
                            if key not in local_tensors:
                                local_tensors[key] = torch.from_numpy(new_arr[klo:khi].view(np.uint8).copy()).view(dt)
                            rel_lo = (lo - klo) * 2 // itemw
                            rel_hi = (hi - klo) * 2 // itemw
                            pieces.append(StagingCopy(key, (slice(rel_lo, rel_hi),), lo * 2, staging[lo * 2 : hi * 2].view(dt)))
                            piece_meta[lo * 2] = (grp, key, (lo - klo) * 2)
                        trainer = SparseXorRecordCodec.Config(capacity_divisor=4).build()
                        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
                        enc = asyncio.run(trainer.encode(local_tensors, executor=executor))
                        if enc is None:
                            raise AssertionError("multi-group encode returned None")
                        rec_meta, raw_bin, _nc, _flags, _offs = _pack_encoded_records(enc, piece_meta, ctx)
                        resp.update({"records_meta": rec_meta})

                    elif check_name == "compress_decompress":
                        cw_old, cw_new = _build_cross_window_bytes(old_seed, delta_seed, np)
                        assert cw_new is not None
                        old_arr = np.frombuffer(cw_old, dtype=np.uint16).copy()
                        new_arr = np.frombuffer(cw_new, dtype=np.uint16).copy()
                        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
                        training = torch.from_numpy(new_arr.view(np.int16).copy())
                        pieces = [StagingCopy("w", (slice(0, 32),), 0, staging.view(torch.int16))]
                        piece_meta = {0: (0, "w", 0)}
                        comp_calls = [0]

                        def _compress(t: Any) -> Any:
                            comp_calls[0] += 1
                            raw = t.view(-1).view(torch.uint8)
                            hdr = torch.tensor([0xA5], dtype=torch.uint8)
                            return torch.cat([hdr, raw.bitwise_xor(0x5A).flip(0)])

                        trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
                        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
                        enc = asyncio.run(trainer.encode({"w": training}, executor=executor, compress=_compress))
                        if enc is None:
                            raise AssertionError("compress encode returned None")
                        rec_meta, raw_bin, _nc, _flags, _offs = _pack_encoded_records(enc, piece_meta, ctx)
                        resp.update({"comp_calls": comp_calls[0], "records_meta": rec_meta})

                    elif check_name == "overflow_fallback":
                        ov_old, ov_over, ov_ok = _build_overflow_bytes(old_seed, delta_seed, np)
                        old_arr = np.frombuffer(ov_old, dtype=np.uint16).copy()
                        over_arr = np.frombuffer(ov_over, dtype=np.uint16).copy()
                        ok_arr = np.frombuffer(ov_ok, dtype=np.uint16).copy()
                        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
                        t_over = torch.from_numpy(over_arr.view(np.int16).copy())
                        t_ok = torch.from_numpy(ok_arr.view(np.int16).copy())
                        pieces = [StagingCopy("w", (slice(0, 256),), 0, staging.view(torch.int16))]
                        piece_meta = {0: (0, "w", 0)}
                        trainer = SparseXorRecordCodec.Config(capacity_divisor=4).build()
                        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
                        enc1 = asyncio.run(trainer.encode({"w": t_over}, executor=executor))
                        staging_after_over = salted_hex(corr_salt, read_bytes(staging))
                        enc2 = asyncio.run(trainer.encode({"w": t_ok}, executor=executor))
                        if enc2 is None:
                            raise AssertionError("second non-overflow push after overflow returned None")
                        rec_meta, raw_bin, _nc, _flags, _offs = _pack_encoded_records(enc2, piece_meta, ctx)
                        resp.update(
                            {
                                "enc1_is_none": enc1 is None,
                                "staging_after_over_sha256": staging_after_over,
                                "staging_after_ok_sha256": salted_hex(corr_salt, read_bytes(staging)),
                                "records_meta": rec_meta,
                            }
                        )
                    else:
                        raise ValueError(f"unknown check_name: {check_name}")
                except Exception as exc:
                    resp["error"] = f"{type(exc).__name__}: {exc}"
                    raw_bin = b""
                send_frame(resp, raw_bin)
                continue

            if cmd == "prep_encode_trainer":
                # Step 1 (untimed): ONLY old_raw exists; delta_seed / local_tensors DO NOT exist yet!
                wname = str(req["workload"])
                r_old_seed = int(req["old_seed"])
                StagingCopy = msd_mod.StagingCopy
                SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                try:
                    spec = _generate_workload_old(wname, r_old_seed, np)
                    old_raw = spec["old"]
                    pieces_spec = spec["pieces"]
                    div = spec["capacity_divisor"]
                    bounds = _key_bounds(pieces_spec)

                    staging = torch.from_numpy(old_raw.view(np.uint8).copy())
                    pieces = []
                    piece_meta = {}
                    for grp, key, lo, hi, dt_name in pieces_spec:
                        dt = _dtype_from_name(torch, dt_name)
                        klo, khi, _ = bounds[key]
                        itemw = 2 if dt_name != "float32" else 4
                        rel_lo = (lo - klo) * 2 // itemw
                        rel_hi = (hi - klo) * 2 // itemw
                        pieces.append(StagingCopy(key, (slice(rel_lo, rel_hi),), lo * 2, staging[lo * 2 : hi * 2].view(dt)))
                        piece_meta[lo * 2] = (grp, key, (lo - klo) * 2)

                    tr_alloc = {"calls": 0, "bytes": 0}
                    trainer = SparseXorRecordCodec.Config(capacity_divisor=div).build()
                    trainer.register_trainer(staging, pieces, allocate=make_tracked_alloc(tr_alloc))
                    prepared["cur"] = {
                        "wname": wname,
                        "old_raw": old_raw,
                        "bounds": bounds,
                        "staging": staging,
                        "piece_meta": piece_meta,
                        "trainer": trainer,
                        "tr_alloc": tr_alloc,
                    }
                    send_frame({"run_nonce": run_nonce, "ready": True, "error": ""})
                except Exception as exc:
                    prepared.pop("cur", None)
                    send_frame({"run_nonce": run_nonce, "ready": False, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "prep_encode_inputs":
                # Step 2 (untimed, ZERO candidate code invoked): construct local_tensors from delta_seed.
                r_delta_seed = int(req["delta_seed"])
                cur = prepared.get("cur")
                if cur is None:
                    send_frame({"run_nonce": run_nonce, "ready": False, "error": "no prepared trainer"})
                    continue
                try:
                    new_raw = _generate_workload_new(cur["wname"], cur["old_raw"], r_delta_seed, np)
                    local_tensors = {}
                    for key, (klo, khi, dt_name) in cur["bounds"].items():
                        dt = _dtype_from_name(torch, dt_name)
                        local_tensors[key] = torch.from_numpy(new_raw[klo:khi].view(np.uint8).copy()).view(dt)
                    cur["local_tensors"] = local_tensors
                    send_frame({"run_nonce": run_nonce, "ready": True, "error": ""})
                except Exception as exc:
                    prepared.pop("cur", None)
                    send_frame({"run_nonce": run_nonce, "ready": False, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "run_encode_round":
                salt_str = str(req["salt"])
                cur = prepared.pop("cur", None)
                if cur is None or "local_tensors" not in cur:
                    send_frame({"run_nonce": run_nonce, "error": "no prepared encode round"})
                    continue
                try:
                    enc = asyncio.run(cur["trainer"].encode(cur["local_tensors"], executor=executor))
                    if enc is None:
                        raise AssertionError(f"{cur['wname']}: encode returned None")
                    rec_meta, raw_bin, none_count, _flags, _offs = _pack_encoded_records(
                        enc, cur["piece_meta"], ctx
                    )
                    staging_sha = salted_hex(salt_str, read_bytes(cur["staging"]))
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": "",
                            "none_count": none_count,
                            "record_count": len(rec_meta),
                            "tr_alloc_calls": cur["tr_alloc"]["calls"],
                            "staging_salted_sha256": staging_sha,
                            "records_meta": rec_meta,
                        },
                        raw_bin,
                    )
                except Exception as exc:
                    send_frame({"run_nonce": run_nonce, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "finish":
                send_frame(
                    {
                        "run_nonce": run_nonce,
                        "loaded_msd_py": ctx["loaded_msd_py"],
                        "loaded_enc_py": ctx["loaded_enc_py"],
                        "tamper_flags": ctx["check_tamper"](),
                        "active_threads_after": int(rt["active_count"]()),
                        "num_threads_after": int(torch.get_num_threads()),
                    }
                )
                break

            send_frame({"run_nonce": run_nonce, "error": f"unknown command: {cmd}"})
    finally:
        executor.shutdown(wait=True)
    return 0


def _scratch_spot_digest(buf_words_i16: Any, indices: list[int], salt_str: str, ctx: Any, rt: Any) -> str:
    h = rt["sha256"](salt_str.encode("utf-8"))
    for wi in indices:
        val = int(buf_words_i16[wi].item()) & 0xFFFF
        h.update(val.to_bytes(2, "little"))
    return h.hexdigest()


def _run_scratch_session(
    init: dict[str, Any],
    rt: Any,
    recv_frame: Any,
    send_frame: Any,
    landlock_info: dict[str, Any],
) -> int:
    ctx = _init_candidate_runtime(rt)
    torch = ctx["torch"]
    np = ctx["np"]
    msd_mod = ctx["msd_mod"]
    enc_mod = ctx["enc_mod"]
    orig_tensor_cls = ctx["orig_tensor_cls"]
    orig_data_ptr = ctx["orig_data_ptr"]
    orig_numel = ctx["orig_numel"]
    orig_element_size = ctx["orig_element_size"]
    make_tracked_alloc = ctx["make_tracked_alloc"]
    run_nonce = str(init["run_nonce"])

    from torch.utils._python_dispatch import TorchDispatchMode

    state: dict[str, Any] = {}
    while True:
        req, _ = recv_frame()
        if req is None:
            break
        cmd = str(req.get("cmd", ""))

        if cmd == "prep_scratch":
            try:
                big_nbytes = 512 * 1024 * 1024
                div = 16
                scratch_delta_seed = int(req["scratch_delta_seed"])
                scratch_salt = str(req["scratch_salt"])

                # Dirty ALL physical pages of both 512 MiB input buffers BEFORE parent samples rss_before.
                staging_big = torch.empty(big_nbytes, dtype=torch.uint8)
                staging_big.fill_(1)
                new_big = torch.empty(big_nbytes // 2, dtype=torch.bfloat16)
                new_big.view(torch.uint8).fill_(1)

                n_words = big_nbytes // 2
                piece_words = n_words // 4
                rng_s = np.random.default_rng(scratch_delta_seed)
                mut_indices: list[int] = []
                sentinel_indices: list[int] = []
                new_i16 = new_big.view(torch.int16)
                for p_i in range(4):
                    base_w = p_i * piece_words
                    chosen = rng_s.choice(piece_words - 32, size=8, replace=False) + base_w + 16
                    for wi in chosen[:4]:
                        w_int = int(wi)
                        mut_indices.append(w_int)
                        xor_v = int(rng_s.integers(1, 0x7FFF))
                        new_i16[w_int] = int((0x0101 ^ xor_v) & 0xFFFF) - (0x10000 if ((0x0101 ^ xor_v) & 0x8000) else 0)
                    for wi in chosen[4:]:
                        sentinel_indices.append(int(wi))
                spot_indices = sorted(mut_indices + sentinel_indices)
                expected_spot_sha = _scratch_spot_digest(new_i16, spot_indices, scratch_salt, ctx, rt)

                StagingCopy = msd_mod.StagingCopy
                big_pieces = [
                    StagingCopy(
                        "w",
                        (slice(i * piece_words, (i + 1) * piece_words),),
                        i * piece_words * 2,
                        staging_big[i * piece_words * 2 : (i + 1) * piece_words * 2].view(torch.bfloat16),
                    )
                    for i in range(4)
                ]
                piece_meta = {i * piece_words * 2: (0, "w", i * piece_words * 2) for i in range(4)}
                state.update(
                    {
                        "big_nbytes": big_nbytes,
                        "div": div,
                        "staging_big": staging_big,
                        "new_big": new_big,
                        "big_pieces": big_pieces,
                        "piece_meta": piece_meta,
                        "spot_indices": spot_indices,
                        "scratch_salt": scratch_salt,
                        "expected_spot_sha": expected_spot_sha,
                    }
                )
                rt["gc_collect"]()
                send_frame(
                    {
                        "run_nonce": run_nonce,
                        "ready": True,
                        "error": "",
                        "staging_nbytes": big_nbytes,
                        "capacity_divisor": div,
                        "spot_indices": spot_indices,
                        "expected_spot_sha256": expected_spot_sha,
                        "landlock": landlock_info,
                    }
                )
            except Exception as exc:
                send_frame({"run_nonce": run_nonce, "ready": False, "error": f"{type(exc).__name__}: {exc}"})
            continue

        if cmd == "run_scratch":
            try:
                SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                staging_big = state["staging_big"]
                new_big = state["new_big"]
                big_pieces = state["big_pieces"]
                piece_meta = state["piece_meta"]
                div = state["div"]
                big_nbytes = state["big_nbytes"]

                alloc_stats = {"calls": 0, "bytes": 0}
                trainer_big = SparseXorRecordCodec.Config(capacity_divisor=div).build()
                send_budget = int(
                    trainer_big.register_trainer(
                        staging_big, big_pieces, allocate=make_tracked_alloc(alloc_stats)
                    )
                )

                input_ptrs = {int(orig_data_ptr(staging_big)), int(orig_data_ptr(new_big))}
                max_temp = [0]
                _alloc_op_tokens = ("empty", "clone", "zeros", "ones", "full", "_to_copy", "cat")

                class _AllocSpy(TorchDispatchMode):
                    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                        res = func(*args, **(kwargs or {}))
                        fname = getattr(func, "__name__", "") or str(func)
                        if isinstance(res, orig_tensor_cls) and any(tok in fname for tok in _alloc_op_tokens):
                            if int(orig_data_ptr(res)) not in input_ptrs:
                                sz = int(orig_numel(res)) * int(orig_element_size(res))
                                if sz > max_temp[0]:
                                    max_temp[0] = sz
                        return res

                with ThreadPoolExecutor(max_workers=2) as ex:
                    with _AllocSpy():
                        enc = asyncio.run(trainer_big.encode({"w": new_big}, executor=ex))
                    if enc is None:
                        raise AssertionError("bounded_scratch encode unexpectedly returned None")
                    rec_meta, raw_bin, _nc, _flags, _offs = _pack_encoded_records(enc, piece_meta, ctx)

                staging_spot_sha = _scratch_spot_digest(
                    staging_big.view(torch.int16), state["spot_indices"], state["scratch_salt"], ctx, rt
                )
                send_frame(
                    {
                        "run_nonce": run_nonce,
                        "error": "",
                        "staging_nbytes": big_nbytes,
                        "capacity_divisor": div,
                        "alloc_calls": alloc_stats["calls"],
                        "alloc_bytes": alloc_stats["bytes"],
                        "send_budget": send_budget,
                        "max_single_temp_bytes": max_temp[0],
                        "staging_spot_sha256": staging_spot_sha,
                        "records_meta": rec_meta,
                        "tamper_flags": ctx["check_tamper"](),
                    },
                    raw_bin,
                )
            except Exception as exc:
                send_frame({"run_nonce": run_nonce, "error": f"{type(exc).__name__}: {exc}"})
            continue

        if cmd == "finish":
            send_frame({"run_nonce": run_nonce, "ok": True})
            break
    return 0


def _run_decode_session(
    init: dict[str, Any],
    rt: Any,
    recv_frame: Any,
    send_frame: Any,
    landlock_info: dict[str, Any],
) -> int:
    ctx = _init_candidate_runtime(rt)
    torch = ctx["torch"]
    np = ctx["np"]
    enc_mod = ctx["enc_mod"]
    saved_refs = ctx["saved_refs"]
    read_bytes = ctx["read_bytes"]
    salted_hex = ctx["salted_hex"]
    make_tracked_alloc = ctx["make_tracked_alloc"]

    # Decode worker receives ONLY old_seed — NEVER delta_seed!
    old_seed = int(init["old_seed"])
    corr_salt = str(init["correctness_salt"])
    run_nonce = str(init["run_nonce"])

    prepared: dict[str, Any] = {}
    executor = ThreadPoolExecutor(max_workers=2)
    try:
        while True:
            req, req_bin = recv_frame()
            if req is None:
                break
            cmd = str(req.get("cmd", ""))

            if cmd == "decode_correctness":
                check_name = str(req["check_name"])
                records_meta = list(req["records_meta"])
                SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                resp: dict[str, Any] = {"run_nonce": run_nonce, "check_name": check_name, "error": ""}
                try:
                    records = _unpack_encoded_records(records_meta, req_bin, torch)
                    if check_name == "bit_exact_special_values":
                        sp_old, _, sp_pieces = _build_special_bytes(old_seed, None, np)
                        old_arr = np.frombuffer(sp_old, dtype=np.uint16).copy()
                        bounds = _key_bounds(sp_pieces)
                        gen_tensors = {
                            key: torch.from_numpy(old_arr[klo:khi].view(np.uint8).copy()).view(_dtype_from_name(torch, dt_name))
                            for key, (klo, khi, dt_name) in bounds.items()
                        }
                        gn_alloc = {"calls": 0, "bytes": 0}
                        gen = SparseXorRecordCodec.Config(capacity_divisor=1).build()
                        batches = gen.decode(records, executor=executor, allocate=make_tracked_alloc(gn_alloc))
                        for _grp, batch in batches.items():
                            ap = batch.on_device(torch.device("cpu"))
                            for key in batch.keys:
                                ap(key, gen_tensors[key])
                        resp.update(
                            {
                                "per_key_sha256": {k: salted_hex(corr_salt, read_bytes(t)) for k, t in gen_tensors.items()},
                                "gn_alloc_calls": gn_alloc["calls"],
                            }
                        )

                    elif check_name == "cross_window_and_reuse":
                        cw_old, _ = _build_cross_window_bytes(old_seed, None, np)
                        old_arr = np.frombuffer(cw_old, dtype=np.uint16).copy()
                        gen_t = torch.from_numpy(old_arr.view(np.int16).copy())
                        gen = SparseXorRecordCodec.Config(capacity_divisor=1).build()
                        batches = gen.decode(records, executor=executor, allocate=saved_refs["torch.empty"])
                        for _g, _k, _o, payload in records:
                            payload.zero_()
                        batches[0].on_device(gen_t.device)("w", gen_t)
                        resp["gen_sha256"] = salted_hex(corr_salt, read_bytes(gen_t))

                    elif check_name == "unchanged_omission":
                        un_old, _, _ = _build_unchanged_bytes(old_seed, None, np)
                        old_arr = np.frombuffer(un_old, dtype=np.uint16).copy()
                        gen_tensors = {
                            f"p{pi}": torch.from_numpy(old_arr[pi * 64 : (pi + 1) * 64].view(np.uint8).copy()).view(torch.bfloat16)
                            for pi in range(6)
                        }
                        gen = SparseXorRecordCodec.Config(capacity_divisor=4).build()
                        batches = gen.decode(records, executor=executor, allocate=saved_refs["torch.empty"])
                        for _grp, batch in batches.items():
                            ap = batch.on_device(torch.device("cpu"))
                            for key in batch.keys:
                                ap(key, gen_tensors[key])
                        rebuilt = b"".join(read_bytes(gen_tensors[f"p{pi}"]) for pi in range(6))
                        resp["rebuilt_sha256"] = salted_hex(corr_salt, rebuilt)

                    elif check_name == "multi_piece_multi_group":
                        mg_old, _, mg_pieces = _build_multi_group_bytes(old_seed, None, np)
                        old_arr = np.frombuffer(mg_old, dtype=np.uint16).copy()
                        bounds = _key_bounds(mg_pieces)
                        gen_tensors = {
                            key: torch.from_numpy(old_arr[klo:khi].view(np.uint8).copy()).view(_dtype_from_name(torch, dt_name))
                            for key, (klo, khi, dt_name) in bounds.items()
                        }
                        records.reverse()
                        gen = SparseXorRecordCodec.Config(capacity_divisor=4).build()
                        batches = gen.decode(records, executor=executor, allocate=saved_refs["torch.empty"])
                        for _g, _k, _o, payload in records:
                            payload.view(torch.uint8).fill_(0xFF)
                        batch_keys = {str(g): sorted(b.keys) for g, b in batches.items()}
                        for _grp, batch in batches.items():
                            ap = batch.on_device(torch.device("cpu"))
                            for key in batch.keys:
                                ap(key, gen_tensors[key])
                        resp.update(
                            {
                                "batch_keys": batch_keys,
                                "per_key_sha256": {k: salted_hex(corr_salt, read_bytes(t)) for k, t in gen_tensors.items()},
                            }
                        )

                    elif check_name == "compress_decompress":
                        cw_old, _ = _build_cross_window_bytes(old_seed, None, np)
                        old_arr = np.frombuffer(cw_old, dtype=np.uint16).copy()
                        gen_t = torch.from_numpy(old_arr.view(np.int16).copy())
                        decomp_calls = [0]

                        def _decompress(t: Any) -> Any:
                            decomp_calls[0] += 1
                            raw = t.view(-1).view(torch.uint8)
                            assert int(raw[0].item()) == 0xA5
                            return raw[1:].flip(0).bitwise_xor(0x5A).contiguous()

                        gen = SparseXorRecordCodec.Config(capacity_divisor=1).build()
                        batches = gen.decode(
                            records, executor=executor, allocate=saved_refs["torch.empty"], decompress=_decompress
                        )
                        batches[0].on_device(gen_t.device)("w", gen_t)
                        resp.update(
                            {
                                "decomp_calls": decomp_calls[0],
                                "gen_sha256": salted_hex(corr_salt, read_bytes(gen_t)),
                            }
                        )

                    elif check_name == "overflow_fallback":
                        # Parent passes raw pre-Push-2 state bytes (`ov_over`), NEVER delta_seed!
                        ov_over_bytes = bytes.fromhex(str(req["base_state_hex"]))
                        over_arr = np.frombuffer(ov_over_bytes, dtype=np.uint16).copy()
                        gen_t = torch.from_numpy(over_arr.view(np.int16).copy())
                        gen = SparseXorRecordCodec.Config(capacity_divisor=4).build()
                        batches = gen.decode(records, executor=executor, allocate=saved_refs["torch.empty"])
                        batches[0].on_device(gen_t.device)("w", gen_t)
                        resp["gen_after_ok_sha256"] = salted_hex(corr_salt, read_bytes(gen_t))

                    else:
                        raise ValueError(f"unknown check_name: {check_name}")
                except Exception as exc:
                    resp["error"] = f"{type(exc).__name__}: {exc}"
                send_frame(resp)
                continue

            if cmd == "decode_scratch":
                # Verify that candidate_scratch's emitted records reconstruct all 16 randomized mutations!
                try:
                    big_nbytes = int(req["staging_nbytes"])
                    div = int(req["capacity_divisor"])
                    spot_indices = [int(i) for i in req["spot_indices"]]
                    scratch_salt = str(req["scratch_salt"])
                    payload_path = Path(str(req["payload_path"]))
                    records_meta = list(req["records_meta"])

                    gen_big = torch.empty(big_nbytes // 2, dtype=torch.bfloat16)
                    gen_big.view(torch.uint8).fill_(1)
                    raw_blob = payload_path.read_bytes()
                    records = _unpack_encoded_records(records_meta, raw_blob, torch)
                    SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                    gen = SparseXorRecordCodec.Config(capacity_divisor=div).build()
                    batches = gen.decode(records, executor=executor, allocate=saved_refs["torch.empty"])
                    for _grp, batch in batches.items():
                        ap = batch.on_device(torch.device("cpu"))
                        for key in batch.keys:
                            if key == "w":
                                ap(key, gen_big)
                    gen_spot_sha = _scratch_spot_digest(gen_big.view(torch.int16), spot_indices, scratch_salt, ctx, rt)
                    del gen_big
                    rt["gc_collect"]()
                    send_frame({"run_nonce": run_nonce, "error": "", "gen_spot_sha256": gen_spot_sha})
                except Exception as exc:
                    send_frame({"run_nonce": run_nonce, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "prep_decode_round":
                # ZERO candidate code invoked during prep; ONLY old_seed received!
                wname = str(req["workload"])
                r_old_seed = int(req["old_seed"])
                payload_path = Path(str(req["payload_path"]))
                records_meta = list(req["records_meta"])
                try:
                    spec = _generate_workload_old(wname, r_old_seed, np)
                    old_raw = spec["old"]
                    bounds = _key_bounds(spec["pieces"])
                    gen_tensors = {
                        key: torch.from_numpy(old_raw[klo:khi].view(np.uint8).copy()).view(_dtype_from_name(torch, dt_name))
                        for key, (klo, khi, dt_name) in bounds.items()
                    }
                    raw_blob = payload_path.read_bytes()
                    records = _unpack_encoded_records(records_meta, raw_blob, torch)
                    prepared["cur"] = {
                        "wname": wname,
                        "capacity_divisor": int(spec["capacity_divisor"]),
                        "reuse_zero": bool(spec["reuse_zero"]),
                        "gen_tensors": gen_tensors,
                        "records": records,
                    }
                    send_frame({"run_nonce": run_nonce, "ready": True, "error": ""})
                except Exception as exc:
                    prepared.pop("cur", None)
                    send_frame({"run_nonce": run_nonce, "ready": False, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "run_decode_round":
                salt_str = str(req["salt"])
                cur = prepared.pop("cur", None)
                if cur is None:
                    send_frame({"run_nonce": run_nonce, "error": "no prepared decode round"})
                    continue
                try:
                    SparseXorRecordCodec = enc_mod.SparseXorRecordCodec
                    gn_alloc = {"calls": 0, "bytes": 0}
                    gen = SparseXorRecordCodec.Config(capacity_divisor=cur["capacity_divisor"]).build()
                    batches = gen.decode(
                        cur["records"],
                        executor=executor,
                        allocate=make_tracked_alloc(gn_alloc),
                    )
                    if cur["reuse_zero"]:
                        for _g, _k, _o, payload in cur["records"]:
                            payload.zero_()
                    for _grp, batch in batches.items():
                        ap = batch.on_device(torch.device("cpu"))
                        for key in batch.keys:
                            ap(key, cur["gen_tensors"][key])
                    gen_sha = {
                        k: salted_hex(salt_str, read_bytes(t)) for k, t in cur["gen_tensors"].items()
                    }
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": "",
                            "gn_alloc_calls": gn_alloc["calls"],
                            "gen_salted_sha256": gen_sha,
                        }
                    )
                except Exception as exc:
                    send_frame({"run_nonce": run_nonce, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "finish":
                send_frame(
                    {
                        "run_nonce": run_nonce,
                        "loaded_msd_py": ctx["loaded_msd_py"],
                        "loaded_enc_py": ctx["loaded_enc_py"],
                        "landlock": landlock_info,
                        "tamper_flags": ctx["check_tamper"](),
                        "active_threads_after": int(rt["active_count"]()),
                        "num_threads_after": int(torch.get_num_threads()),
                    }
                )
                break

            send_frame({"run_nonce": run_nonce, "error": f"unknown command: {cmd}"})
    finally:
        executor.shutdown(wait=True)
    return 0


def main() -> int:
    import argparse

    # Capture ALL trusted stdlib primitives in a frozen MappingProxyType BEFORE
    # importing torch, numpy, or candidate code (zero mutable globals or stack dict).
    hdr_struct = struct.Struct("!II")
    rt = MappingProxyType(
        {
            "perf_counter": time.perf_counter,
            "monotonic": time.monotonic,
            "gc_collect": gc.collect,
            "json_dumps": json.dumps,
            "json_loads": json.loads,
            "os_read": os.read,
            "os_write": os.write,
            "os_close": os.close,
            "sha256": hashlib.sha256,
            "ctypes_string_at": ctypes.string_at,
            "active_count": threading.active_count,
        }
    )

    def _write_all_fd(fd: int, data: bytes) -> None:
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = rt["os_write"](fd, view[written:])
            if n <= 0:
                raise OSError("short write to observation pipe")
            written += n

    def _read_exact_fd(fd: int, nbytes: int) -> bytes | None:
        if nbytes == 0:
            return b""
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = rt["os_read"](fd, nbytes - len(buf))
            if not chunk:
                if not buf:
                    return None
                raise EOFError("truncated interactive pipe frame")
            buf.extend(chunk)
        return bytes(buf)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output-fd", type=int, default=None)
    parser.add_argument("--req-fd", type=int, default=None)
    parser.add_argument("--resp-fd", type=int, default=None)
    parser.add_argument("--init", type=Path, default=None)
    args = parser.parse_args()

    if args.input is not None and args.output_fd is not None:
        payload = rt["json_loads"](args.input.read_text(encoding="utf-8"))
        phase = str(payload["phase"])
        run_nonce = payload["run_nonce"]
        snapshot_dir = Path(payload.get("snapshot_dir", sys.path[-1])).resolve()
        _install_torchtitan_redirect(snapshot_dir)

        import numpy as np
        import torch

        if phase == "baseline":
            out = _run_baseline_phase(payload, torch, np, rt)
        elif phase == "baseline_probe":
            out = _run_baseline_probe_phase(payload, torch, np, rt)
        else:
            raise ValueError(f"invalid one-shot worker phase: {phase!r}")
        out["run_nonce"] = run_nonce
        encoded = rt["json_dumps"](out, ensure_ascii=False).encode("utf-8")
        try:
            _write_all_fd(args.output_fd, encoded)
        finally:
            rt["os_close"](args.output_fd)
        return 0

    if args.req_fd is not None and args.resp_fd is not None and args.init is not None:
        init = rt["json_loads"](args.init.read_text(encoding="utf-8"))
        phase = str(init["phase"])
        snapshot_dir = Path(init.get("snapshot_dir", sys.path[-1])).resolve()
        _install_torchtitan_redirect(snapshot_dir)

        # Enforce Landlock filesystem allowlist & RLIMIT_FSIZE BEFORE importing candidate code!
        landlock_info = _apply_worker_sandbox(init, phase, snapshot_dir)

        req_fd = int(args.req_fd)
        resp_fd = int(args.resp_fd)

        def recv_frame() -> tuple[dict[str, Any] | None, bytes]:
            prefix = _read_exact_fd(req_fd, hdr_struct.size)
            if prefix is None:
                return None, b""
            jlen, blen = hdr_struct.unpack(prefix)
            jbytes = _read_exact_fd(req_fd, jlen)
            bbytes = _read_exact_fd(req_fd, blen)
            if jbytes is None or bbytes is None:
                return None, b""
            return rt["json_loads"](jbytes.decode("utf-8")), bbytes

        def send_frame(obj: dict[str, Any], bin_payload: bytes = b"") -> None:
            jbytes = rt["json_dumps"](obj, ensure_ascii=False).encode("utf-8")
            _write_all_fd(resp_fd, hdr_struct.pack(len(jbytes), len(bin_payload)))
            _write_all_fd(resp_fd, jbytes)
            if bin_payload:
                _write_all_fd(resp_fd, bin_payload)

        try:
            if phase == "candidate_encode":
                return _run_encode_session(init, rt, recv_frame, send_frame, landlock_info)
            if phase == "candidate_scratch":
                return _run_scratch_session(init, rt, recv_frame, send_frame, landlock_info)
            if phase == "candidate_decode":
                return _run_decode_session(init, rt, recv_frame, send_frame, landlock_info)
            raise ValueError(f"invalid interactive worker phase: {phase!r}")
        finally:
            for fd in (req_fd, resp_fd):
                try:
                    rt["os_close"](fd)
                except OSError:
                    pass

    raise ValueError("must provide either (--input, --output-fd) or (--req-fd, --resp-fd, --init)")


if __name__ == "__main__":
    raise SystemExit(main())
