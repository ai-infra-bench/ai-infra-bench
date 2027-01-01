#!/usr/bin/env python3
"""Deterministic fresh-seed checkpoint workload generator and ground-truth verifier."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKLOAD_NAMES: tuple[str, ...] = (
    "dense_mixed_256m",
    "transformer_layers_192m",
)

# Buffer layouts: (name, nbytes, dtype_name, shape)
_DENSE_SPECS: tuple[tuple[str, int, str, tuple[int, ...]], ...] = (
    ("encoder.layer0.weight", 128 << 20, "float32", (4096, 8192)),
    ("encoder.layer1.weight", 48 << 20, "bfloat16", (4096, 6144)),
    ("decoder.proj.weight", 32 << 20, "float16", (4096, 4096)),
    ("optimizer.exp_avg_sq", 32 << 20, "int64", (4096, 1024)),
    ("shared.backing", 16 << 20, "uint8", (16 << 20,)),
)
LARGEST_TENSOR_MIB: float = 128.0

_LAYER_COUNT = 5
_LAYER_BYTES = 32 << 20  # 5 * 32 MiB = 160 MiB
_LAYER_MOE_BYTES = 32 << 20  # 32 MiB shared backing for MoE expert views -> 192 MiB total

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "int64": torch.int64,
    "int32": torch.int32,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

_TILE_U64 = 8192  # 64 KiB stripe
_RNG_POOL = ThreadPoolExecutor(max_workers=4)


def _fill_array_from_bg(buf: np.ndarray, bg: np.random.SFC64) -> None:
    """Overwrite every byte of uint8 ndarray `buf` with non-affine high-entropy bytes.

    Uses 64-bit integer multiplication by odd row multipliers plus per-row addition
    (carry-propagating, non-linear over GF(2)) so CRC32 has no affine XOR shortcut.
    """
    n = len(buf)
    if n == 0:
        return
    u64_count = n // 8
    full_rows = u64_count // _TILE_U64
    if full_rows > 0:
        tile = bg.random_raw(_TILE_U64)
        mults = bg.random_raw(full_rows) | np.uint64(1)
        adds = bg.random_raw(full_rows)
        u64_view = buf[: full_rows * _TILE_U64 * 8].view(np.uint64).reshape(full_rows, _TILE_U64)
        if full_rows >= 256:
            def _fill_stripe(idx: int) -> None:
                lo = (full_rows * idx) // 4
                hi = (full_rows * (idx + 1)) // 4
                sub = u64_view[lo:hi]
                np.multiply(tile[None, :], mults[lo:hi, None], out=sub)
                np.add(sub, adds[lo:hi, None], out=sub)
            list(_RNG_POOL.map(_fill_stripe, range(4)))
        else:
            np.multiply(tile[None, :], mults[:, None], out=u64_view)
            np.add(u64_view, adds[:, None], out=u64_view)
    rem_off = full_rows * _TILE_U64 * 8
    rem_bytes = n - rem_off
    if rem_bytes > 0:
        rem_u64 = (rem_bytes + 7) // 8
        raw = bg.random_raw(rem_u64).view(np.uint8)
        buf[rem_off:] = raw[:rem_bytes]


class WorkloadArena:
    """Reusable per-tensor backing buffers overwritten freshly on every seed."""

    def __init__(self) -> None:
        self._dense_bufs: list[np.ndarray] | None = None
        self._layer_bufs: list[np.ndarray] | None = None
        self._layer_moe_buf: np.ndarray | None = None

    def _ensure_dense(self) -> list[np.ndarray]:
        if self._dense_bufs is None:
            self._dense_bufs = [np.empty(nbytes, dtype=np.uint8) for _, nbytes, _, _ in _DENSE_SPECS]
        return self._dense_bufs

    def _ensure_layers(self) -> tuple[list[np.ndarray], np.ndarray]:
        if self._layer_bufs is None:
            self._layer_bufs = [np.empty(_LAYER_BYTES, dtype=np.uint8) for _ in range(_LAYER_COUNT)]
        if self._layer_moe_buf is None:
            self._layer_moe_buf = np.empty(_LAYER_MOE_BYTES, dtype=np.uint8)
        return self._layer_bufs, self._layer_moe_buf

    def build(self, workload_name: str, seed_hex: str) -> dict[str, Any]:
        seed_int = int(seed_hex, 16)
        bg = np.random.SFC64(seed_int)

        if workload_name == "dense_mixed_256m":
            bufs = self._ensure_dense()
            state: dict[str, Any] = {}
            for (name, _, dtype_name, shape), buf in zip(_DENSE_SPECS, bufs):
                _fill_array_from_bg(buf, bg)
                state[name] = torch.from_numpy(buf).view(_DTYPE_MAP[dtype_name]).reshape(shape)
            shared = state["shared.backing"]
            state["shared.full_alias"] = shared.view(shared.shape)
            state["shared.head_view"] = shared[4096 : (8 << 20) + 4096].view(2048, 4096)
            state["shared.strided_slice"] = shared[128 : (2 << 20) + 128 : 2]
            state["empty.zero_f32"] = torch.empty(0, dtype=torch.float32)
            state["nested_meta"] = {
                "step": int(seed_int & 0xFFFFFF),
                "tag": f"dense-{seed_hex[:12]}",
                "scales": [1.0, 0.5, 0.25],
                "inner": {"flag": True, "version": 2},
            }
            return state

        if workload_name == "transformer_layers_192m":
            layer_bufs, moe_buf = self._ensure_layers()
            dtypes = ("float32", "bfloat16", "float16", "int32", "float32")
            state = {}
            for idx, buf in enumerate(layer_bufs):
                _fill_array_from_bg(buf, bg)
                dt_name = dtypes[idx % len(dtypes)]
                dt = _DTYPE_MAP[dt_name]
                elem_sz = torch.empty(0, dtype=dt).element_size()
                cols = 2048
                rows = (_LAYER_BYTES // elem_sz) // cols
                state[f"blocks.{idx:02d}.weight"] = torch.from_numpy(buf).view(dt).reshape(rows, cols)

            _fill_array_from_bg(moe_buf, bg)
            moe_flat = torch.from_numpy(moe_buf).view(torch.float16)
            state["moe_experts"] = {
                "backing": moe_flat,
                "expert_0": moe_flat[0 : 4 * 1024 * 1024].view(2048, 2048),
                "expert_1_transposed": moe_flat[4 * 1024 * 1024 : 8 * 1024 * 1024].view(1024, 4096).transpose(0, 1),
                "expert_2_strided": moe_flat[8 * 1024 * 1024 : 14 * 1024 * 1024 : 3],
            }
            state["empty.matrix"] = torch.empty((0, 4), dtype=torch.int64)
            state["meta"] = {
                "epoch": int((seed_int >> 16) & 0xFFFF),
                "rank_tag": f"layers-{seed_hex[:12]}",
            }
            return state

        raise ValueError(f"unknown workload_name: {workload_name!r}")


def expected_payload_bytes(workload_name: str) -> int:
    if workload_name == "dense_mixed_256m":
        return sum(sz for _, sz, _, _ in _DENSE_SPECS)
    if workload_name == "transformer_layers_192m":
        return _LAYER_COUNT * _LAYER_BYTES + _LAYER_MOE_BYTES
    raise ValueError(f"unknown workload_name: {workload_name!r}")


class _NestedTorchSaveObj:
    """Object whose __reduce__ performs a nested torch.save and yields raw bytes."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor

    def __reduce__(self):
        buf = io.BytesIO()
        torch.save(self.tensor, buf)
        return bytes, (buf.getvalue(),)


def build_edge_objects(seed_hex: str) -> dict[str, Any]:
    """Freshly allocated edge-case objects covering views, aliases, empty, small, nested save, plain metadata."""
    seed_int = int(seed_hex, 16)
    bg = np.random.SFC64(seed_int)

    def mk_buf(nbytes: int) -> np.ndarray:
        arr = np.empty(nbytes, dtype=np.uint8)
        _fill_array_from_bg(arr, bg)
        return arr

    base_arr = mk_buf(400_000 * 4)
    base_t = torch.from_numpy(base_arr).view(torch.float32)

    bf16_arr = mk_buf(4096 * 2)
    f16_arr = mk_buf(2048 * 2)
    i64_arr = mk_buf(1024 * 8)
    mat_arr = mk_buf(64 * 128 * 4)

    mixed_dict = {
        "view_slice": base_t[123:90123],
        "base_full": base_t,
        "base_alias": base_t.view(base_t.shape),
        "strided_view": base_t[7:50007:3],
        "transposed": torch.from_numpy(mat_arr).view(torch.float32).reshape(64, 128).transpose(0, 1),
        "bf16": torch.from_numpy(bf16_arr).view(torch.bfloat16),
        "f16": torch.from_numpy(f16_arr).view(torch.float16).reshape(32, 64),
        "i64": torch.from_numpy(i64_arr).view(torch.int64),
        "empty_i64": torch.empty(0, dtype=torch.int64),
        "empty_2d": torch.empty((0, 7), dtype=torch.float32),
        "nested": [1, f"tag-{seed_hex[:8]}", {"tiny": torch.ones(3, 5, dtype=torch.float16), "flag": False}],
    }

    many_small = {
        f"s{i:03d}": torch.from_numpy(mk_buf((i + 1) * 16)).view(torch.float32)
        for i in range(120)
    }

    plain_meta = {"step": int(seed_int & 0xFFFF), "name": f"plain-{seed_hex[:10]}", "vals": [1, 2.5, None, True]}

    nested_t = torch.from_numpy(mk_buf(8192 * 4)).view(torch.float32)
    nested_save_obj = {
        "nested_obj": _NestedTorchSaveObj(nested_t),
        "plain_tensor": torch.from_numpy(mk_buf(1024 * 4)).view(torch.float32),
    }

    single_buf_obj = {
        "a": torch.from_numpy(mk_buf(3 << 20)).view(torch.float32),
        "b": torch.from_numpy(mk_buf(512 << 10)).view(torch.bfloat16),
    }

    trunc_obj = {"tiny": torch.from_numpy(mk_buf(4096)).view(torch.int32)}

    engine_obj = {
        "module": {
            "w": torch.from_numpy(mk_buf(2 << 20)).view(torch.float32).reshape(512, 1024),
            "b": torch.from_numpy(mk_buf(4096)).view(torch.float32),
        },
        "step": 19,
    }

    memo_a = {"x": torch.from_numpy(mk_buf(256 << 10)).view(torch.float32)}
    memo_b = {"x": torch.from_numpy(mk_buf(256 << 10)).view(torch.float32)}

    return {
        "mixed_dict": mixed_dict,
        "many_small": many_small,
        "plain_meta": plain_meta,
        "nested_save_obj": nested_save_obj,
        "single_buf_obj": single_buf_obj,
        "trunc_obj": trunc_obj,
        "engine_obj": engine_obj,
        "memo_a": memo_a,
        "memo_b": memo_b,
    }


def _tensor_salted_digest(tensor: torch.Tensor, salt: bytes) -> str:
    h = hashlib.sha256(salt)
    h.update(f"{tensor.dtype}|{tuple(tensor.shape)}|{tuple(tensor.stride())}|{tensor.storage_offset()}".encode("utf-8"))
    if tensor.numel() > 0:
        flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        h.update(memoryview(flat.numpy()))
    return h.hexdigest()


def _verify_local_headers_and_descriptors(fp: Any, infos: list[zipfile.ZipInfo], name_label: str) -> None:
    """Verify every ZIP local file header and data descriptor CRC32/size against central directory."""
    fp.seek(0, io.SEEK_END)
    total_size = fp.tell()

    for info in infos:
        lh_off = int(info.header_offset)
        fp.seek(lh_off)
        lh = fp.read(30)
        if len(lh) != 30 or lh[:4] != b"PK\x03\x04":
            raise ValueError(f"invalid ZIP local file header for {info.filename!r} in {name_label}")
        _, flags, _, _, _, lh_crc, lh_comp, lh_uncomp, fname_len, extra_len = struct.unpack("<HHHHHIIIHH", lh[4:30])
        data_off = lh_off + 30 + fname_len + extra_len
        data_end = data_off + int(info.compress_size)
        if data_end > total_size:
            raise ValueError(f"ZIP entry {info.filename!r} extends beyond EOF in {name_label}")

        if flags & 0x0008:
            # Data descriptor follows entry payload; may begin with optional PK\x07\x08 signature
            # and may use 32-bit (12/16 bytes) or ZIP64 64-bit (20/24 bytes) size fields.
            fp.seek(data_end)
            dd_raw = fp.read(24)
            pos = 4 if dd_raw[:4] == b"PK\x07\x08" else 0
            if len(dd_raw) < pos + 12:
                raise ValueError(f"truncated ZIP data descriptor for {info.filename!r} in {name_label}")
            dd_crc32, dd_comp32, dd_uncomp32 = struct.unpack("<III", dd_raw[pos : pos + 12])
            ok32 = (
                dd_crc32 == int(info.CRC)
                and dd_comp32 == int(info.compress_size)
                and dd_uncomp32 == int(info.file_size)
            )
            ok64 = False
            if not ok32 and len(dd_raw) >= pos + 20:
                dd_crc64, dd_comp64, dd_uncomp64 = struct.unpack("<IQQ", dd_raw[pos : pos + 20])
                ok64 = (
                    dd_crc64 == int(info.CRC)
                    and dd_comp64 == int(info.compress_size)
                    and dd_uncomp64 == int(info.file_size)
                )
            if not (ok32 or ok64):
                raise ValueError(
                    f"ZIP data descriptor CRC32/size mismatch for {info.filename!r} in {name_label}: "
                    f"dd_crc=0x{dd_crc32:08x} expected=0x{int(info.CRC):08x}"
                )
        else:
            if lh_crc != int(info.CRC):
                raise ValueError(
                    f"ZIP local header CRC32 mismatch for {info.filename!r} in {name_label}: "
                    f"lh_crc=0x{lh_crc:08x} expected=0x{int(info.CRC):08x}"
                )
            if lh_comp != 0xFFFFFFFF and lh_comp != int(info.compress_size):
                raise ValueError(f"ZIP local header compress_size mismatch for {info.filename!r} in {name_label}")
            if lh_uncomp != 0xFFFFFFFF and lh_uncomp != int(info.file_size):
                raise ValueError(f"ZIP local header file_size mismatch for {info.filename!r} in {name_label}")


def verify_zip_archive(source: Path | Any, *, min_payload_bytes: int = 0, label: str = "archive") -> dict[str, Any]:
    """Strictly verify ZIP structure, local headers, data descriptors, central dir, and CRC32."""
    name_label = source.name if isinstance(source, Path) else label
    with zipfile.ZipFile(source, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC32/integrity failure on member {bad_member!r} in {name_label}")
        infos = zf.infolist()
        if not infos:
            raise ValueError(f"ZIP archive {name_label} contains no entries")
        _verify_local_headers_and_descriptors(zf.fp, infos, name_label)
        data_bytes = 0
        data_entries = 0
        for info in infos:
            if "/data/" in info.filename:
                data_entries += 1
                data_bytes += int(info.file_size)
                if info.file_size > 0 and info.CRC == 0:
                    actual_crc = zipfile.zlib.crc32(zf.read(info.filename)) & 0xFFFFFFFF
                    if actual_crc != 0:
                        raise ValueError(f"ZIP member {info.filename!r} has zero CRC32 for non-zero-CRC data")
        if min_payload_bytes > 0 and data_bytes < min_payload_bytes:
            raise ValueError(
                f"ZIP archive {name_label} tensor data payload {data_bytes} < expected {min_payload_bytes}"
            )
        return {
            "entries": len(infos),
            "data_entries": data_entries,
            "data_bytes": data_bytes,
        }


def _collect_storage_groups(obj: Any, prefix: str, ptr_map: dict[int, list[str]]) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.numel() > 0:
            ptr = int(obj.untyped_storage().data_ptr())
            ptr_map.setdefault(ptr, []).append(prefix)
    elif isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            _collect_storage_groups(obj[k], f"{prefix}.{k}", ptr_map)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _collect_storage_groups(item, f"{prefix}[{i}]", ptr_map)


def _canonical_alias_partition(obj: Any) -> list[list[str]]:
    ptr_map: dict[int, list[str]] = {}
    _collect_storage_groups(obj, "root", ptr_map)
    return sorted(sorted(group) for group in ptr_map.values())


def verify_loaded_object_parity(loaded: Any, expected: Any, salt: bytes, *, path_label: str = "root") -> None:
    """Recursively verify exact tensor bytes, dtype, shape, storage_offset, metadata, and shared-storage aliasing."""
    if isinstance(expected, _NestedTorchSaveObj):
        if not isinstance(loaded, bytes):
            raise ValueError(f"{path_label}: expected nested torch.save bytes, got {type(loaded)!r}")
        with zipfile.ZipFile(io.BytesIO(loaded), "r") as nested_zf:
            if nested_zf.testzip() is not None:
                raise ValueError(f"{path_label}: nested torch.save ZIP failed testzip()")
        inner_tensor = torch.load(io.BytesIO(loaded), map_location="cpu", weights_only=True)
        verify_loaded_object_parity(inner_tensor, expected.tensor, salt, path_label=f"{path_label}.nested_tensor")
        return

    if isinstance(expected, torch.Tensor):
        if type(loaded) is not torch.Tensor:
            raise ValueError(f"{path_label}: expected exact torch.Tensor, got {type(loaded)!r}")
        if loaded.device.type != "cpu":
            raise ValueError(f"{path_label}: expected CPU tensor, got {loaded.device}")
        if loaded.dtype != expected.dtype:
            raise ValueError(f"{path_label}: dtype mismatch {loaded.dtype} != {expected.dtype}")
        if tuple(loaded.shape) != tuple(expected.shape):
            raise ValueError(f"{path_label}: shape mismatch {tuple(loaded.shape)} != {tuple(expected.shape)}")
        if tuple(loaded.stride()) != tuple(expected.stride()):
            raise ValueError(f"{path_label}: stride mismatch {tuple(loaded.stride())} != {tuple(expected.stride())}")
        if int(loaded.storage_offset()) != int(expected.storage_offset()):
            raise ValueError(
                f"{path_label}: storage_offset mismatch {loaded.storage_offset()} != {expected.storage_offset()}"
            )
        got_dig = _tensor_salted_digest(loaded, salt)
        exp_dig = _tensor_salted_digest(expected, salt)
        if got_dig != exp_dig:
            raise ValueError(f"{path_label}: bitwise salted SHA-256 mismatch ({got_dig[:16]} != {exp_dig[:16]})")
        return

    if isinstance(expected, dict):
        if not isinstance(loaded, dict):
            raise ValueError(f"{path_label}: expected dict, got {type(loaded)!r}")
        if set(loaded.keys()) != set(expected.keys()):
            raise ValueError(f"{path_label}: dict keys mismatch {sorted(map(str, loaded))} != {sorted(map(str, expected))}")
        for k in expected:
            verify_loaded_object_parity(loaded[k], expected[k], salt, path_label=f"{path_label}[{k!r}]")
    elif isinstance(expected, (list, tuple)):
        if type(loaded) is not type(expected) or len(loaded) != len(expected):
            raise ValueError(f"{path_label}: sequence mismatch {type(loaded)}/{len(loaded)} vs {type(expected)}/{len(expected)}")
        for i, (lv, ev) in enumerate(zip(loaded, expected)):
            verify_loaded_object_parity(lv, ev, salt, path_label=f"{path_label}[{i}]")
    else:
        if loaded != expected or type(loaded) is not type(expected):
            raise ValueError(f"{path_label}: value mismatch {loaded!r} != {expected!r}")

    if path_label == "root":
        exp_alias = _canonical_alias_partition(expected)
        got_alias = _canonical_alias_partition(loaded)
        if got_alias != exp_alias:
            raise ValueError(f"shared-storage aliasing mismatch: got={got_alias} expected={exp_alias}")
