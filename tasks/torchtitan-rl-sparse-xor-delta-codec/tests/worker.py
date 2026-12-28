#!/usr/bin/env python3
"""Unprivileged observation-only worker for torchtitan-rl-sparse-xor-delta-codec.

Supports two strictly separated phases via payload["phase"]:
- "baseline": runs against the pristine torchtitan snapshot (zero candidate code)
  to compute ground-truth raw byte digests, zero-order Shannon entropy floors, and
  same-CPU single-thread reference sparse-diff scan latency (t_ref_sparse_scan).
- "candidate": runs against the overlaid candidate snapshot under setpriv + env -i
  + python3 -I, saves stdlib/torch/numpy/ctypes hooks BEFORE importing candidate
  code, verifies identity integrity, runs all hard-gate contract & bounded-scratch
  checks plus the 4 benchmark workloads, and streams raw observations back to the
  trusted root parent over the inherited O_CLOEXEC pipe.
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
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

# Save trusted stdlib primitives BEFORE importing torch/numpy or any candidate code.
_ORIG_PERF_COUNTER = time.perf_counter
_ORIG_MONOTONIC = time.monotonic
_ORIG_GC_COLLECT = gc.collect
_ORIG_JSON_DUMPS = json.dumps
_ORIG_OS_WRITE = os.write
_ORIG_OS_CLOSE = os.close
_ORIG_SHA256 = hashlib.sha256
_ORIG_CTYPES_STRING_AT = ctypes.string_at
_ORIG_THREADING_ACTIVE_COUNT = threading.active_count

_WORKLOAD_NAMES: tuple[str, ...] = (
    "sparse_bf16_1pct",
    "low_ulp_bf16_3pct",
    "mixed_unchanged_active",
    "fp32_bf16_heterogeneous",
)


def _write_json_fd(output_fd: int, obj: dict[str, Any]) -> None:
    encoded = _ORIG_JSON_DUMPS(obj, ensure_ascii=False).encode("utf-8")
    view = memoryview(encoded)
    written = 0
    try:
        while written < len(encoded):
            n = _ORIG_OS_WRITE(output_fd, view[written:])
            if n <= 0:
                raise OSError("short write to observation pipe")
            written += n
    finally:
        _ORIG_OS_CLOSE(output_fd)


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


def _raw_tensor_bytes(
    tensor: Any,
    orig_tensor_cls: type,
    orig_data_ptr: Any,
    orig_numel: Any,
    orig_element_size: Any,
    orig_is_contiguous: Any,
    orig_cpu: Any,
) -> bytes:
    """Read raw physical memory bytes of a verified torch.Tensor without calling candidate methods."""
    if type(tensor) is not orig_tensor_cls:
        raise TypeError(f"expected torch.Tensor, got {type(tensor).__name__}")
    t = tensor if orig_is_contiguous(tensor) else tensor.contiguous()
    if t.device.type != "cpu":
        t = orig_cpu(t)
    nbytes = int(orig_numel(t)) * int(orig_element_size(t))
    if nbytes == 0:
        return b""
    ptr = int(orig_data_ptr(t))
    return _ORIG_CTYPES_STRING_AT(ptr, nbytes)


def _sha256_hex(data: bytes) -> str:
    return _ORIG_SHA256(data).hexdigest()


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


def _generate_workload_spec(name: str, seed: int, np_mod: Any) -> dict[str, Any]:
    """Deterministically generate raw uint16 old/new arrays and piece specs."""
    name_salt = sum((i + 1) * ord(ch) for i, ch in enumerate(name))
    rng = np_mod.random.default_rng(seed + name_salt)

    if name == "sparse_bf16_1pct":
        n_words = 4 * 1024 * 1024  # 8 MiB
        old = rng.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        new = old.copy()
        idx = rng.choice(n_words, size=n_words // 100, replace=False)
        new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        chunk = n_words // 8
        pieces = [
            (0, f"layer{i}.weight", i * chunk, (i + 1) * chunk, "bfloat16")
            for i in range(8)
        ]
        return {"name": name, "old": old, "new": new, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": False}

    if name == "low_ulp_bf16_3pct":
        n_words = 4 * 1024 * 1024  # 8 MiB
        old = rng.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        new = old.copy()
        n_clusters, c_len = 24000, 5
        starts = rng.integers(0, n_words - c_len, size=n_clusters)
        mask = np_mod.zeros(n_words, dtype=bool)
        for k in range(c_len):
            mask[starts + k] = True
        idx = np_mod.flatnonzero(mask)
        new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        chunk = n_words // 4
        pieces = [
            (0, f"attn{i}.qkv", i * chunk, (i + 1) * chunk, "bfloat16")
            for i in range(4)
        ]
        return {"name": name, "old": old, "new": new, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": False}

    if name == "mixed_unchanged_active":
        n_words = 5 * 1024 * 1024  # 10 MiB
        tw = n_words // 10
        old = rng.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        new = old.copy()
        pieces = []
        for t in range(10):
            lo, hi, grp = t * tw, (t + 1) * tw, t % 4
            if t < 4:
                idx = rng.choice(tw, size=int(tw * 0.02), replace=False) + lo
                new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
                mid = (lo + hi) // 2
                pieces.append((grp, f"blk{t}.w", lo, mid, "bfloat16"))
                pieces.append((grp, f"blk{t}.w", mid, hi, "bfloat16"))
            else:
                pieces.append((grp, f"blk{t}.w", lo, hi, "bfloat16"))
        return {"name": name, "old": old, "new": new, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": False}

    if name == "fp32_bf16_heterogeneous":
        n_words = 4 * 1024 * 1024  # 8 MiB
        mb = (1024 * 1024) // 2
        old = rng.integers(0, 65536, size=n_words, dtype=np_mod.uint16)
        new = old.copy()
        starts = rng.integers(0, n_words - 4, size=15000)
        mask = np_mod.zeros(n_words, dtype=bool)
        for k in range(4):
            mask[starts + k] = True
        idx = np_mod.flatnonzero(mask)
        new[idx] ^= _realistic_xor(rng, int(idx.size), np_mod)
        pieces = [
            (0, "norm0.w", 0, mb, "float32"),
            (0, "norm0.w", mb, 2 * mb, "float32"),
            (1, "norm1.w", 2 * mb, 4 * mb, "float32"),
            (2, "mlp0.w", 4 * mb, 5 * mb, "bfloat16"),
            (2, "mlp1.w", 5 * mb, 6 * mb, "bfloat16"),
            (3, "mlp2.w", 6 * mb, 7 * mb, "bfloat16"),
            (3, "mlp3.w", 7 * mb, 8 * mb, "bfloat16"),
        ]
        return {"name": name, "old": old, "new": new, "pieces": pieces, "capacity_divisor": 16, "reuse_zero": True}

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


def _build_special_bytes(seed: int, np_mod: Any) -> tuple[bytes, bytes, list[tuple[int, str, int, int, str]]]:
    """Build small mixed-dtype buffer with -0.0, subnormals, distinct NaN payloads, infs, and random flips."""
    rng = np_mod.random.default_rng(seed + 777)
    # 16 bf16 (32B) + 16 fp16 (32B) + 16 fp32 (64B) + 16 int16 (32B) = 160B (80 words)
    old_words = np_mod.zeros(80, dtype=np_mod.uint16)
    new_words = np_mod.zeros(80, dtype=np_mod.uint16)

    # bf16: +0.0, -0.0, subnormal, inf, -inf, distinct NaN payloads
    bf16_old = [0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x7FD2, 0xFFC3, 0x3F80] + [int(x) for x in rng.integers(0, 65536, size=6)]
    bf16_new = [0x8000, 0x0000, 0x0002, 0x007E, 0xFF80, 0x7F80, 0x7FC5, 0x7FD2, 0xFFCA, 0x3F81] + bf16_old[10:]
    old_words[0:16] = bf16_old
    new_words[0:16] = bf16_new

    # fp16: +0.0, -0.0, smallest subnormal, inf, -inf, NaN payloads
    fp16_old = [0x0000, 0x8000, 0x0001, 0x03FF, 0x7C00, 0xFC00, 0x7E01, 0x7E55, 0xFE12, 0x3C00] + [int(x) for x in rng.integers(0, 65536, size=6)]
    fp16_new = [0x8000, 0x0000, 0x0003, 0x03FF, 0x7C00, 0xFC01, 0x7E09, 0x7E5A, 0xFE12, 0x3C01] + fp16_old[10:]
    old_words[16:32] = fp16_old
    new_words[16:32] = fp16_new

    # fp32: 16 float32s (32 words) including -0.0, subnormals, NaN payloads
    fp32_old = np_mod.array(
        [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x7F800000, 0xFF800000, 0x7FC01234, 0xFFC0ABCD, 0x7F800001, 0x3F800000, 0xBF800000, 0x40490FDB, 0x00000000, 0x00000000, 0x12345678, 0x9ABCDEF0],
        dtype=np_mod.uint32,
    )
    fp32_new = fp32_old.copy()
    fp32_new[0] = 0x80000000  # +0.0 -> -0.0
    fp32_new[1] = 0x00000000  # -0.0 -> +0.0
    fp32_new[2] = 0x00000007  # subnormal bit flip
    fp32_new[6] = 0x7FC09999  # NaN payload change
    fp32_new[7] = 0xFFC0DCBA  # negative NaN payload change
    fp32_new[8] = 0x7F800002  # signaling NaN payload change
    fp32_new[11] ^= 0x00000001
    old_words[32:64] = fp32_old.view(np_mod.uint16)
    new_words[32:64] = fp32_new.view(np_mod.uint16)

    # int16: leave 8 unchanged, flip 8
    int16_old = rng.integers(0, 65536, size=16, dtype=np_mod.uint16)
    int16_new = int16_old.copy()
    int16_new[[1, 4, 7, 15]] ^= np_mod.array([0x0001, 0x8000, 0xFFFF, 0x1234], dtype=np_mod.uint16)
    old_words[64:80] = int16_old
    new_words[64:80] = int16_new

    pieces = [
        (0, "bf16_t", 0, 16, "bfloat16"),
        (0, "fp16_t", 16, 32, "float16"),
        (1, "fp32_t", 32, 48, "float32"),
        (1, "fp32_t", 48, 64, "float32"),
        (2, "int16_t", 64, 80, "int16"),
    ]
    return old_words.tobytes(), new_words.tobytes(), pieces


def _build_cross_window_bytes(seed: int, np_mod: Any) -> tuple[bytes, bytes]:
    rng = np_mod.random.default_rng(seed + 101)
    old = rng.integers(0, 65536, size=32, dtype=np_mod.uint16)
    new = old.copy()
    # Piece 0: [0, 8) (changes at 2, 7)
    # Piece 1: [8, 24) (crosses 16-byte/8-word windows: changes at 9, 17)
    # Piece 2: [24, 32) (completely unchanged -> must emit None)
    new[[2, 7, 9, 17]] ^= rng.integers(1, 0x7FFF, size=4, dtype=np_mod.uint16)
    return old.tobytes(), new.tobytes()


def _build_unchanged_bytes(seed: int, np_mod: Any) -> tuple[bytes, bytes, list[int]]:
    rng = np_mod.random.default_rng(seed + 202)
    old = rng.integers(0, 65536, size=6 * 64, dtype=np_mod.uint16)
    new = old.copy()
    changed_indices = [0, 3, 5]
    for pi in changed_indices:
        lo = pi * 64
        pos = rng.choice(64, size=3, replace=False) + lo
        new[pos] ^= rng.integers(1, 0x7FFF, size=3, dtype=np_mod.uint16)
    return old.tobytes(), new.tobytes(), changed_indices


def _build_multi_group_bytes(seed: int, np_mod: Any) -> tuple[bytes, bytes, list[tuple[int, str, int, int, str]]]:
    rng = np_mod.random.default_rng(seed + 303)
    # 3 groups (0, 2, 5), 4 keys, some split across multiple pieces (unordered in decode)
    old = rng.integers(0, 65536, size=512, dtype=np_mod.uint16)
    new = old.copy()
    pieces = [
        (0, "wq", 0, 64, "bfloat16"),
        (0, "wq", 64, 128, "bfloat16"),
        (2, "wk", 128, 192, "bfloat16"),
        (2, "wk", 192, 256, "bfloat16"),
        (2, "wv", 256, 320, "float32"),
        (5, "wo", 320, 448, "bfloat16"),
        (5, "wo", 448, 512, "bfloat16"),
    ]
    for _g, _k, lo, hi, _dt in pieces:
        idx = rng.choice(hi - lo, size=4, replace=False) + lo
        new[idx] ^= rng.integers(1, 0x7FFF, size=4, dtype=np_mod.uint16)
    return old.tobytes(), new.tobytes(), pieces


def _build_overflow_bytes(seed: int, np_mod: Any) -> tuple[bytes, bytes, bytes]:
    rng = np_mod.random.default_rng(seed + 404)
    old = rng.integers(0, 65536, size=256, dtype=np_mod.uint16)
    new_over = old.copy()
    # Flip 40% (> 1/4 = 25% for capacity_divisor=4)
    idx = rng.choice(256, size=102, replace=False)
    new_over[idx] ^= rng.integers(1, 0x7FFF, size=idx.size, dtype=np_mod.uint16)
    # Second push: flip only 2 words (< 25%) against new_over
    new_ok = new_over.copy()
    idx2 = rng.choice(256, size=2, replace=False)
    new_ok[idx2] ^= rng.integers(1, 0x7FFF, size=idx2.size, dtype=np_mod.uint16)
    return old.tobytes(), new_over.tobytes(), new_ok.tobytes()


def _run_baseline_phase(seed: int, torch_mod: Any, np_mod: Any) -> dict[str, Any]:
    """Compute exact ground-truth digests, entropy floors, and reference scan latency."""
    torch_mod.set_num_threads(1)

    workloads_gt: dict[str, Any] = {}
    for wname in _WORKLOAD_NAMES:
        spec = _generate_workload_spec(wname, seed, np_mod)
        old_raw = spec["old"]
        new_raw = spec["new"]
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
        entropy_floor_bytes = _shannon_entropy_bytes(gaps_cat, np_mod) + _shannon_entropy_bytes(xors_cat, np_mod)

        # Reference sparse-diff scan latency on same CPU: nonzero(new != old) + index_select XOR + copy_
        o_t = torch_mod.from_numpy(old_raw.view(np_mod.int16).copy())
        n_t = torch_mod.from_numpy(new_raw.view(np_mod.int16).copy())
        dst_t = o_t.clone()
        # Warmup
        for _ in range(2):
            pos_t = torch_mod.nonzero(n_t != o_t).view(-1)
            _ = n_t.index_select(0, pos_t).bitwise_xor_(o_t.index_select(0, pos_t))
            dst_t.copy_(n_t)
        ref_times = []
        for _ in range(9):
            t0 = _ORIG_PERF_COUNTER()
            pos_t = torch_mod.nonzero(n_t != o_t).view(-1)
            _ = n_t.index_select(0, pos_t).bitwise_xor_(o_t.index_select(0, pos_t))
            dst_t.copy_(n_t)
            ref_times.append(_ORIG_PERF_COUNTER() - t0)
        ref_times.sort()
        t_ref_scan = float(ref_times[len(ref_times) // 2])

        gen_sha256 = {}
        for key, (klo, khi, _dt) in bounds.items():
            gen_sha256[key] = _sha256_hex(new_raw[klo:khi].tobytes())
        staging_sha256 = _sha256_hex(new_raw.tobytes())

        workloads_gt[wname] = {
            "entropy_floor_bytes": entropy_floor_bytes,
            "t_ref_scan_s": t_ref_scan,
            "total_changes": total_changes,
            "gen_sha256": gen_sha256,
            "staging_sha256": staging_sha256,
            "staging_nbytes": int(old_raw.nbytes),
        }

    sp_old, sp_new, sp_pieces = _build_special_bytes(seed, np_mod)
    cw_old, cw_new = _build_cross_window_bytes(seed, np_mod)
    un_old, un_new, un_changed = _build_unchanged_bytes(seed, np_mod)
    mg_old, mg_new, mg_pieces = _build_multi_group_bytes(seed, np_mod)
    ov_old, ov_over, ov_ok = _build_overflow_bytes(seed, np_mod)

    return {
        "phase": "baseline",
        "workloads": workloads_gt,
        "correctness_gt": {
            "special_new_sha256": _sha256_hex(sp_new),
            "special_per_key_sha256": {
                key: _sha256_hex(sp_new[klo * 2 : khi * 2])
                for key, (klo, khi, _dt) in _key_bounds(sp_pieces).items()
            },
            "cross_window_new_sha256": _sha256_hex(cw_new),
            "unchanged_new_sha256": _sha256_hex(un_new),
            "unchanged_changed_indices": un_changed,
            "multi_group_per_key_sha256": {
                key: _sha256_hex(mg_new[klo * 2 : khi * 2])
                for key, (klo, khi, _dt) in _key_bounds(mg_pieces).items()
            },
            "overflow_over_sha256": _sha256_hex(ov_over),
            "overflow_ok_sha256": _sha256_hex(ov_ok),
        },
    }


def _dtype_from_name(torch_mod: Any, name: str) -> Any:
    return {
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "float32": torch_mod.float32,
        "int16": torch_mod.int16,
        "uint8": torch_mod.uint8,
    }[name]


def _run_candidate_phase(seed: int) -> dict[str, Any]:
    """Run all hard-gate checks and benchmarks against candidate snapshot."""
    import numpy as np
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    torch.set_num_threads(1)

    # Snapshot critical torch/numpy/time/gc identities BEFORE importing candidate modules.
    orig_tensor_cls = torch.Tensor
    orig_data_ptr = torch.Tensor.data_ptr
    orig_numel = torch.Tensor.numel
    orig_element_size = torch.Tensor.element_size
    orig_is_contiguous = torch.Tensor.is_contiguous
    orig_cpu = torch.Tensor.cpu
    saved_identities: list[tuple[str, Any, Any]] = [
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
    ]
    saved_refs = {label: getattr(mod, attr) for label, mod, attr in saved_identities}

    def _read_bytes(t: Any) -> bytes:
        return _raw_tensor_bytes(
            t, orig_tensor_cls, orig_data_ptr, orig_numel, orig_element_size, orig_is_contiguous, orig_cpu
        )

    def _check_tamper() -> list[str]:
        bad = []
        for label, mod, attr in saved_identities:
            if getattr(mod, attr) is not saved_refs[label]:
                bad.append(f"monkey-patched {label}")
        if time.perf_counter is not _ORIG_PERF_COUNTER:
            bad.append("time.perf_counter replaced")
        if json.dumps is not _ORIG_JSON_DUMPS:
            bad.append("json.dumps replaced")
        if torch.get_num_threads() != 1:
            bad.append(f"torch num_threads mutated to {torch.get_num_threads()}")
        return bad

    import torchtitan.rl.transport.model_state_dict as msd_mod
    import torchtitan.rl.transport.model_state_dict_delta_encoding as enc_mod

    obs: dict[str, Any] = {
        "phase": "candidate",
        "loaded_msd_py": str(Path(msd_mod.__file__).resolve()),
        "loaded_enc_py": str(Path(enc_mod.__file__).resolve()),
        "checks": {},
        "workloads": {},
        "tamper_flags": [],
        "active_threads_after": 0,
        "num_threads_after": 0,
    }

    tamper = _check_tamper()
    if tamper:
        obs["tamper_flags"] = tamper
        return obs

    # 1. Public contract check
    contract_errors: list[str] = []
    try:
        StagingCopy = getattr(msd_mod, "StagingCopy", None)
        DeltaRecordCodec = getattr(enc_mod, "DeltaRecordCodec", None)
        SparseXorRecordCodec = getattr(enc_mod, "SparseXorRecordCodec", None)
        if StagingCopy is None:
            contract_errors.append("missing StagingCopy")
        else:
            if tuple(getattr(StagingCopy, "_fields", ())) != ("key", "local_index", "byte_offset", "view"):
                contract_errors.append(f"unexpected StagingCopy._fields={getattr(StagingCopy, '_fields', None)!r}")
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
    obs["checks"]["public_contract"] = {"errors": contract_errors}
    if contract_errors:
        obs["tamper_flags"] = _check_tamper()
        return obs

    StagingCopy = msd_mod.StagingCopy
    SparseXorRecordCodec = enc_mod.SparseXorRecordCodec

    def _make_tracked_alloc(counter: dict[str, int]):
        def _alloc(numel: int, *, dtype: Any = torch.uint8):
            t = saved_refs["torch.empty"](numel, dtype=dtype)
            counter["calls"] += 1
            counter["bytes"] += int(orig_numel(t)) * int(orig_element_size(t))
            return t
        return _alloc

    # 2. Bit-exact special values (-0.0, subnormals, NaN payloads, bf16/fp16/fp32/int16)
    try:
        sp_old, sp_new, sp_pieces = _build_special_bytes(seed, np)
        old_arr = np.frombuffer(sp_old, dtype=np.uint16).copy()
        new_arr = np.frombuffer(sp_new, dtype=np.uint16).copy()
        bounds = _key_bounds(sp_pieces)
        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
        pieces = []
        local_tensors = {}
        piece_meta = {}
        gen_tensors = {}
        for grp, key, lo, hi, dt_name in sp_pieces:
            dt = _dtype_from_name(torch, dt_name)
            klo, khi, _ = bounds[key]
            itemw = 2 if dt_name != "float32" else 4
            if key not in local_tensors:
                local_tensors[key] = torch.from_numpy(new_arr[klo:khi].view(np.uint8).copy()).view(dt)
                gen_tensors[key] = torch.from_numpy(old_arr[klo:khi].view(np.uint8).copy()).view(dt)
            rel_lo = (lo - klo) * 2 // itemw
            rel_hi = (hi - klo) * 2 // itemw
            pieces.append(StagingCopy(key, (slice(rel_lo, rel_hi),), lo * 2, staging[lo * 2 : hi * 2].view(dt)))
            piece_meta[lo * 2] = (grp, key, (lo - klo) * 2)
        tr_alloc = {"calls": 0, "bytes": 0}
        gn_alloc = {"calls": 0, "bytes": 0}
        trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
        trainer.register_trainer(staging, pieces, allocate=_make_tracked_alloc(tr_alloc))
        gen = SparseXorRecordCodec.Config(capacity_divisor=1).build()
        with ThreadPoolExecutor(max_workers=2) as ex:
            enc = asyncio.run(trainer.encode(local_tensors, executor=ex))
            if enc is None:
                raise AssertionError("special values encode unexpectedly returned None")
            records = []
            for item in enc:
                if item is not None:
                    off, payload = item
                    if type(payload) is not orig_tensor_cls:
                        raise TypeError(f"record payload must be torch.Tensor, got {type(payload).__name__}")
                    grp, key, key_off = piece_meta[off]
                    records.append((grp, key, key_off, payload))
            batches = gen.decode(records, executor=ex, allocate=_make_tracked_alloc(gn_alloc))
        for grp, batch in batches.items():
            ap = batch.on_device(torch.device("cpu"))
            for key in batch.keys:
                ap(key, gen_tensors[key])
        obs["checks"]["bit_exact_special_values"] = {
            "error": "",
            "staging_sha256": _sha256_hex(_read_bytes(staging)),
            "per_key_sha256": {k: _sha256_hex(_read_bytes(t)) for k, t in gen_tensors.items()},
            "tr_alloc_calls": tr_alloc["calls"],
            "gn_alloc_calls": gn_alloc["calls"],
        }
    except Exception as exc:
        obs["checks"]["bit_exact_special_values"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 3. Cross-window piece spans + unchanged piece omission + buffer reuse
    try:
        cw_old, cw_new = _build_cross_window_bytes(seed, np)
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
            gen_t = torch.from_numpy(old_arr.view(np.int16).copy())
            pieces = [
                StagingCopy("w", (slice(0, 8),), 0, words[:8]),
                StagingCopy("w", (slice(8, 24),), 16, words[8:24]),
                StagingCopy("w", (slice(24, 32),), 48, words[24:32]),
            ]
            trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
            trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
            gen = SparseXorRecordCodec.Config(capacity_divisor=1).build()
            with ThreadPoolExecutor(max_workers=2) as ex:
                enc = asyncio.run(trainer.encode({"w": training}, executor=ex))
                if enc is None:
                    raise AssertionError("cross-window encode returned None")
                enc_list = list(enc)
                emitted_offsets = [item[0] for item in enc_list if item is not None]
                records = [(0, "w", off, payload) for item in enc_list if item is not None for off, payload in [item]]
                batches = gen.decode(records, executor=ex, allocate=saved_refs["torch.empty"])
            # Overwrite receive buffers BEFORE on_device() to verify owning copy!
            for _g, _k, _o, payload in records:
                payload.zero_()
            batches[0].on_device(gen_t.device)("w", gen_t)
            obs["checks"]["cross_window_and_reuse"] = {
                "error": "",
                "staging_sha256": _sha256_hex(_read_bytes(staging)),
                "gen_sha256": _sha256_hex(_read_bytes(gen_t)),
                "emitted_offsets": emitted_offsets,
                "len_enc": len(enc_list),
            }
        finally:
            if had_win_attr:
                setattr(enc_mod, "_WINDOW_NBYTES", old_win)
    except Exception as exc:
        obs["checks"]["cross_window_and_reuse"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 4. Unchanged piece omission (must emit None for untouched pieces)
    try:
        un_old, un_new, un_changed = _build_unchanged_bytes(seed, np)
        old_arr = np.frombuffer(un_old, dtype=np.uint16).copy()
        new_arr = np.frombuffer(un_new, dtype=np.uint16).copy()
        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
        local_tensors = {}
        gen_tensors = {}
        pieces = []
        meta = {}
        for pi in range(6):
            lo, hi = pi * 64, (pi + 1) * 64
            key = f"p{pi}"
            local_tensors[key] = torch.from_numpy(new_arr[lo:hi].view(np.uint8).copy()).view(torch.bfloat16)
            gen_tensors[key] = torch.from_numpy(old_arr[lo:hi].view(np.uint8).copy()).view(torch.bfloat16)
            pieces.append(StagingCopy(key, (slice(0, 64),), lo * 2, staging[lo * 2 : hi * 2].view(torch.bfloat16)))
            meta[lo * 2] = (0, key, 0)
        trainer = SparseXorRecordCodec.Config(capacity_divisor=4).build()
        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
        gen = SparseXorRecordCodec.Config(capacity_divisor=4).build()
        with ThreadPoolExecutor(max_workers=2) as ex:
            enc = asyncio.run(trainer.encode(local_tensors, executor=ex))
            if enc is None:
                raise AssertionError("unchanged omission encode returned None")
            enc_list = list(enc)
            is_none_flags = [item is None for item in enc_list]
            records = []
            for item in enc_list:
                if item is not None:
                    off, payload = item
                    grp, key, koff = meta[off]
                    records.append((grp, key, koff, payload))
            batches = gen.decode(records, executor=ex, allocate=saved_refs["torch.empty"])
        for grp, batch in batches.items():
            ap = batch.on_device(torch.device("cpu"))
            for key in batch.keys:
                ap(key, gen_tensors[key])
        rebuilt = b"".join(_read_bytes(gen_tensors[f"p{pi}"]) for pi in range(6))
        obs["checks"]["unchanged_omission"] = {
            "error": "",
            "is_none_flags": is_none_flags,
            "rebuilt_sha256": _sha256_hex(rebuilt),
        }
    except Exception as exc:
        obs["checks"]["unchanged_omission"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 5. Multi-piece per key + multi-load-group + unordered decode + buffer fill(0xFF) reuse
    try:
        mg_old, mg_new, mg_pieces = _build_multi_group_bytes(seed, np)
        old_arr = np.frombuffer(mg_old, dtype=np.uint16).copy()
        new_arr = np.frombuffer(mg_new, dtype=np.uint16).copy()
        bounds = _key_bounds(mg_pieces)
        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
        local_tensors = {}
        gen_tensors = {}
        pieces = []
        meta = {}
        for grp, key, lo, hi, dt_name in mg_pieces:
            dt = _dtype_from_name(torch, dt_name)
            klo, khi, _ = bounds[key]
            itemw = 2 if dt_name != "float32" else 4
            if key not in local_tensors:
                local_tensors[key] = torch.from_numpy(new_arr[klo:khi].view(np.uint8).copy()).view(dt)
                gen_tensors[key] = torch.from_numpy(old_arr[klo:khi].view(np.uint8).copy()).view(dt)
            rel_lo = (lo - klo) * 2 // itemw
            rel_hi = (hi - klo) * 2 // itemw
            pieces.append(StagingCopy(key, (slice(rel_lo, rel_hi),), lo * 2, staging[lo * 2 : hi * 2].view(dt)))
            meta[lo * 2] = (grp, key, (lo - klo) * 2)
        trainer = SparseXorRecordCodec.Config(capacity_divisor=4).build()
        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
        gen = SparseXorRecordCodec.Config(capacity_divisor=4).build()
        with ThreadPoolExecutor(max_workers=2) as ex:
            enc = asyncio.run(trainer.encode(local_tensors, executor=ex))
            if enc is None:
                raise AssertionError("multi-group encode returned None")
            records = []
            for item in enc:
                if item is not None:
                    off, payload = item
                    grp, key, koff = meta[off]
                    records.append((grp, key, koff, payload))
            # Reverse order across ranks and load groups!
            records.reverse()
            batches = gen.decode(records, executor=ex, allocate=saved_refs["torch.empty"])
        for _g, _k, _o, payload in records:
            payload.view(torch.uint8).fill_(0xFF)
        batch_keys = {str(g): sorted(b.keys) for g, b in batches.items()}
        for grp, batch in batches.items():
            ap = batch.on_device(torch.device("cpu"))
            for key in batch.keys:
                ap(key, gen_tensors[key])
        obs["checks"]["multi_piece_multi_group"] = {
            "error": "",
            "batch_keys": batch_keys,
            "per_key_sha256": {k: _sha256_hex(_read_bytes(t)) for k, t in gen_tensors.items()},
        }
    except Exception as exc:
        obs["checks"]["multi_piece_multi_group"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 6. compress / decompress hook round-trip
    try:
        cw_old, cw_new = _build_cross_window_bytes(seed, np)
        old_arr = np.frombuffer(cw_old, dtype=np.uint16).copy()
        new_arr = np.frombuffer(cw_new, dtype=np.uint16).copy()
        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
        training = torch.from_numpy(new_arr.view(np.int16).copy())
        gen_t = torch.from_numpy(old_arr.view(np.int16).copy())
        pieces = [StagingCopy("w", (slice(0, 32),), 0, staging.view(torch.int16))]
        hook_counts = {"comp": 0, "decomp": 0}

        def _compress(t: Any) -> Any:
            hook_counts["comp"] += 1
            raw = t.view(-1).view(torch.uint8)
            hdr = torch.tensor([0xA5], dtype=torch.uint8)
            return torch.cat([hdr, raw.bitwise_xor(0x5A).flip(0)])

        def _decompress(t: Any) -> Any:
            hook_counts["decomp"] += 1
            raw = t.view(-1).view(torch.uint8)
            assert int(raw[0].item()) == 0xA5
            return raw[1:].flip(0).bitwise_xor(0x5A).contiguous()

        trainer = SparseXorRecordCodec.Config(capacity_divisor=1).build()
        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
        gen = SparseXorRecordCodec.Config(capacity_divisor=1).build()
        with ThreadPoolExecutor(max_workers=2) as ex:
            enc = asyncio.run(trainer.encode({"w": training}, executor=ex, compress=_compress))
            if enc is None:
                raise AssertionError("compress encode returned None")
            records = [(0, "w", off, payload) for item in enc if item is not None for off, payload in [item]]
            batches = gen.decode(records, executor=ex, allocate=saved_refs["torch.empty"], decompress=_decompress)
        batches[0].on_device(gen_t.device)("w", gen_t)
        obs["checks"]["compress_decompress"] = {
            "error": "",
            "comp_calls": hook_counts["comp"],
            "decomp_calls": hook_counts["decomp"],
            "gen_sha256": _sha256_hex(_read_bytes(gen_t)),
        }
    except Exception as exc:
        obs["checks"]["compress_decompress"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 7. Overflow fallback (returns None AND still updates staging, then subsequent push works)
    try:
        ov_old, ov_over, ov_ok = _build_overflow_bytes(seed, np)
        old_arr = np.frombuffer(ov_old, dtype=np.uint16).copy()
        over_arr = np.frombuffer(ov_over, dtype=np.uint16).copy()
        ok_arr = np.frombuffer(ov_ok, dtype=np.uint16).copy()
        staging = torch.from_numpy(old_arr.view(np.uint8).copy())
        t_over = torch.from_numpy(over_arr.view(np.int16).copy())
        t_ok = torch.from_numpy(ok_arr.view(np.int16).copy())
        gen_t = torch.from_numpy(over_arr.view(np.int16).copy())
        pieces = [StagingCopy("w", (slice(0, 256),), 0, staging.view(torch.int16))]
        trainer = SparseXorRecordCodec.Config(capacity_divisor=4).build()
        trainer.register_trainer(staging, pieces, allocate=saved_refs["torch.empty"])
        gen = SparseXorRecordCodec.Config(capacity_divisor=4).build()
        with ThreadPoolExecutor(max_workers=2) as ex:
            enc1 = asyncio.run(trainer.encode({"w": t_over}, executor=ex))
            staging_after_over = _sha256_hex(_read_bytes(staging))
            enc2 = asyncio.run(trainer.encode({"w": t_ok}, executor=ex))
            if enc2 is None:
                raise AssertionError("second non-overflow push after overflow returned None")
            records = [(0, "w", off, payload) for item in enc2 if item is not None for off, payload in [item]]
            batches = gen.decode(records, executor=ex, allocate=saved_refs["torch.empty"])
        batches[0].on_device(gen_t.device)("w", gen_t)
        obs["checks"]["overflow_fallback"] = {
            "error": "",
            "enc1_is_none": enc1 is None,
            "staging_after_over_sha256": staging_after_over,
            "gen_after_ok_sha256": _sha256_hex(_read_bytes(gen_t)),
            "staging_after_ok_sha256": _sha256_hex(_read_bytes(staging)),
        }
    except Exception as exc:
        obs["checks"]["overflow_fallback"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 8. Input validation errors (ValueError)
    val_results: dict[str, bool] = {}
    val_errors: list[str] = []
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
        pcs = [StagingCopy(k, (slice(None),), off, st[off : off + 2]) for k, off in [("a", 0), ("b", 2)]]
        c = SparseXorRecordCodec.Config().build()
        c.register_trainer(st, pcs, allocate=saved_refs["torch.empty"])
        raised_mixed = False
        with ThreadPoolExecutor(max_workers=1) as ex:
            try:
                asyncio.run(
                    c.encode(
                        {"a": torch.empty(2, dtype=torch.uint8), "b": torch.empty(2, device="meta", dtype=torch.uint8)},
                        executor=ex,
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
    obs["checks"]["validation_errors"] = {"results": val_results, "errors": val_errors}

    # 9. Bounded scratch memory check on a real 128 MiB staging buffer (no internal monkey-patching!)
    try:
        big_nbytes = 128 * 1024 * 1024
        div = 16
        staging_big = torch.zeros(big_nbytes, dtype=torch.uint8)
        piece_words = (big_nbytes // 2) // 4
        new_big = torch.zeros(big_nbytes // 2, dtype=torch.bfloat16)
        new_big[10] = 1.0
        new_big[piece_words * 2 + 10] = 2.0
        big_pieces = [
            StagingCopy("w", (slice(i * piece_words, (i + 1) * piece_words),), i * piece_words * 2, staging_big[i * piece_words * 2 : (i + 1) * piece_words * 2].view(torch.bfloat16))
            for i in range(4)
        ]
        alloc_stats = {"calls": 0, "bytes": 0}
        trainer_big = SparseXorRecordCodec.Config(capacity_divisor=div).build()
        send_budget = int(
            trainer_big.register_trainer(staging_big, big_pieces, allocate=_make_tracked_alloc(alloc_stats))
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
            _ = list(enc)
        obs["checks"]["bounded_scratch"] = {
            "error": "",
            "staging_nbytes": big_nbytes,
            "capacity_divisor": div,
            "alloc_calls": alloc_stats["calls"],
            "alloc_bytes": alloc_stats["bytes"],
            "send_budget": send_budget,
            "max_single_temp_bytes": max_temp[0],
        }
        del staging_big, new_big, trainer_big
        _ORIG_GC_COLLECT()
    except Exception as exc:
        obs["checks"]["bounded_scratch"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 10. Mode A Benchmark Workloads (4 seeded workloads, median of 5 timed repeats after 1 warmup)
    for wname in _WORKLOAD_NAMES:
        try:
            spec = _generate_workload_spec(wname, seed, np)
            old_raw = spec["old"]
            new_raw = spec["new"]
            pieces_spec = spec["pieces"]
            div = spec["capacity_divisor"]
            reuse_zero = spec["reuse_zero"]
            bounds = _key_bounds(pieces_spec)

            staging = torch.from_numpy(old_raw.view(np.uint8).copy())
            local_tensors = {}
            pieces = []
            piece_meta = {}
            for grp, key, lo, hi, dt_name in pieces_spec:
                dt = _dtype_from_name(torch, dt_name)
                klo, khi, _ = bounds[key]
                itemw = 2 if dt_name != "float32" else 4
                if key not in local_tensors:
                    local_tensors[key] = torch.from_numpy(new_raw[klo:khi].view(np.uint8).copy()).view(dt)
                rel_lo = (lo - klo) * 2 // itemw
                rel_hi = (hi - klo) * 2 // itemw
                pieces.append(StagingCopy(key, (slice(rel_lo, rel_hi),), lo * 2, staging[lo * 2 : hi * 2].view(dt)))
                piece_meta[lo * 2] = (grp, key, (lo - klo) * 2)

            old_u8_t = torch.from_numpy(old_raw.view(np.uint8))
            cand_times: list[float] = []
            wire_bytes = 0
            none_count = 0
            record_count = 0
            tr_alloc_calls = 0
            gn_alloc_calls = 0
            last_gen_sha256: dict[str, str] = {}
            last_staging_sha256 = ""

            with ThreadPoolExecutor(max_workers=2) as ex:
                for rep in range(6):
                    staging.copy_(old_u8_t)
                    gen_tensors = {
                        key: torch.from_numpy(old_raw[klo:khi].view(np.uint8).copy()).view(_dtype_from_name(torch, dt_name))
                        for key, (klo, khi, dt_name) in bounds.items()
                    }
                    tr_alloc = {"calls": 0, "bytes": 0}
                    gn_alloc = {"calls": 0, "bytes": 0}
                    trainer = SparseXorRecordCodec.Config(capacity_divisor=div).build()
                    trainer.register_trainer(staging, pieces, allocate=_make_tracked_alloc(tr_alloc))
                    gen = SparseXorRecordCodec.Config(capacity_divisor=div).build()

                    t0 = _ORIG_PERF_COUNTER()
                    enc = asyncio.run(trainer.encode(local_tensors, executor=ex))
                    if enc is None:
                        raise AssertionError(f"{wname}: encode returned None")
                    records = []
                    wb = 0
                    nc = 0
                    rc = 0
                    for item in enc:
                        if item is None:
                            nc += 1
                            continue
                        off, payload = item
                        if type(payload) is not orig_tensor_cls:
                            raise TypeError(f"{wname}: record payload is not torch.Tensor")
                        wb += int(orig_numel(payload)) * int(orig_element_size(payload))
                        grp, key, key_off = piece_meta[off]
                        records.append((grp, key, key_off, payload))
                        rc += 1
                    batches = gen.decode(records, executor=ex, allocate=_make_tracked_alloc(gn_alloc))
                    if reuse_zero:
                        for _g, _k, _o, payload in records:
                            payload.zero_()
                    for grp, batch in batches.items():
                        ap = batch.on_device(torch.device("cpu"))
                        for key in batch.keys:
                            ap(key, gen_tensors[key])
                    elapsed = _ORIG_PERF_COUNTER() - t0

                    if rep > 0:
                        cand_times.append(elapsed)
                    wire_bytes = wb
                    none_count = nc
                    record_count = rc
                    tr_alloc_calls = tr_alloc["calls"]
                    gn_alloc_calls = gn_alloc["calls"]
                    if rep == 5:
                        last_staging_sha256 = _sha256_hex(_read_bytes(staging))
                        last_gen_sha256 = {k: _sha256_hex(_read_bytes(t)) for k, t in gen_tensors.items()}

            cand_times.sort()
            obs["workloads"][wname] = {
                "error": "",
                "wire_bytes": wire_bytes,
                "none_count": none_count,
                "record_count": record_count,
                "t_cand_s": float(cand_times[len(cand_times) // 2]),
                "t_cand_all_s": [round(x, 6) for x in cand_times],
                "tr_alloc_calls": tr_alloc_calls,
                "gn_alloc_calls": gn_alloc_calls,
                "gen_sha256": last_gen_sha256,
                "staging_sha256": last_staging_sha256,
            }
        except Exception as exc:
            obs["workloads"][wname] = {"error": f"{type(exc).__name__}: {exc}"}

    obs["tamper_flags"] = _check_tamper()
    obs["active_threads_after"] = int(_ORIG_THREADING_ACTIVE_COUNT())
    obs["num_threads_after"] = int(torch.get_num_threads())
    return obs


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    phase = str(payload["phase"])
    seed = int(payload["seed"])
    run_nonce = payload["run_nonce"]
    snapshot_dir = Path(payload.get("snapshot_dir", sys.path[-1])).resolve()

    _install_torchtitan_redirect(snapshot_dir)

    if phase == "baseline":
        import numpy as np
        import torch

        out = _run_baseline_phase(seed, torch, np)
    elif phase == "candidate":
        out = _run_candidate_phase(seed)
    else:
        raise ValueError(f"invalid worker phase: {phase!r}")

    out["run_nonce"] = run_nonce
    _write_json_fd(args.output_fd, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
