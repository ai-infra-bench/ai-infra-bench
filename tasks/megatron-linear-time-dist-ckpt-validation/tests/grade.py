#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for megatron-linear-time-dist-ckpt-validation.

Pure stdlib trusted parent (never imports torch or megatron):
1. Full-tree os.walk(followlinks=False) scan rejecting symlinks and special files in
   /workspace/Megatron-LM; verifies NO file under megatron/ outside
   megatron/core/dist_checkpointing/ was modified, added, or deleted.
2. Materializes read-only root-owned baseline and restricted-overlay candidate snapshots.
3. Generates deterministic edge cases, 200 randomized multi-dimensional parity cases,
   6 multi-regime MoE benchmark workloads, and 3 post-benchmark decoy invalid plans
   using pure JSON specs (ZERO expected verdicts sent to the candidate worker).
4. Runs two strictly separated unprivileged worker phases:
   - Phase 1 ("baseline"): pristine snapshot computes ground-truth verdicts and
     canonical (global_plan, metadata) digests via torch's reference
     DefaultSavePlanner._create_global_plan, plus per-workload median t_base_w and
     physical lower bound t_floor_w (create_default_global_save_plan + O(N)
     bounds/volume pass with zero overlap check).
   - Phase 2 ("candidate"): overlaid candidate snapshot invokes ONLY the public
     MCoreSavePlanner interface (never importing global_plan_validation directly),
     with pre-import saved stdlib timers/writers and anti-monkey-patch checks on
     torch.distributed.checkpoint.default_planner.
5. Grades hard gates (exact verdict parity, plan/metadata/planner_data parity,
   anti-tampering, decoy invalid plans) and Mode A hardware-invariant log-roofline
   speedup score atomically via float_reward.write_float_reward_atomic.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import secrets
import stat
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib

ALLOWED_SUBTREE_PREFIX = "core/dist_checkpointing/"
DEADZONE_SPEEDUP = 1.15
BENCH_TRIALS = 3

WORKLOAD_NAMES: tuple[str, ...] = (
    "moe_regular_grid_valid",
    "moe_regular_grid_tail_dup",
    "moe_1d_irregular_valid",
    "moe_1d_irregular_overlap",
    "moe_2d_irregular_valid",
    "moe_3d_irregular_overlap",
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
        buf = bytearray()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)
    finally:
        os.close(fd)


def _write_readonly_file_excl(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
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


_UPSTREAM_ALLOWED_SYMLINKS = {
    "CLAUDE.md": "AGENTS.md",
    "megatron/core/models/hybrid/CLAUDE.md": "AGENTS.md",
}


def _scan_repo_full_tree(cand_root: Path) -> None:
    """Reject any symlink (outside exact unmodified upstream doc symlinks) or special file."""
    if not cand_root.exists():
        raise FileNotFoundError(f"missing candidate repo root: {cand_root}")
    for dirpath, dirnames, filenames in os.walk(cand_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_root)
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in list(dirnames) + list(filenames):
            entry = cur / name
            rel_posix = (rel_dir / name if str(rel_dir) != "." else Path(name)).as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(entry)
                if _UPSTREAM_ALLOWED_SYMLINKS.get(rel_posix) == target:
                    continue
                raise RuntimeError(f"symlink rejected in candidate repo: {rel_posix} -> {target}")
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise RuntimeError(f"unsupported special file rejected in candidate repo: {rel_posix}")


def _read_tree_files(pkg_root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(pkg_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(pkg_root)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"symlink rejected in megatron tree: {dp}")
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected in megatron tree: {dp}")
            if d == "__pycache__":
                dirnames.remove(d)
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            fp = cur / f
            rel = (rel_dir / f if str(rel_dir) != "." else Path(f)).as_posix()
            full_rel = f"megatron/{rel}"
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode) and _UPSTREAM_ALLOWED_SYMLINKS.get(full_rel) == os.readlink(fp):
                continue
            files[rel] = _read_regular_file_nofollow(fp)
    return files


def _build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> list[str]:
    """Build read-only baseline and restricted-overlay candidate snapshots.

    Only files under megatron/core/dist_checkpointing/ may be edited, added, or deleted.
    """
    _scan_repo_full_tree(cand_repo)

    base_pkg = baseline_repo / "megatron"
    cand_pkg = cand_repo / "megatron"
    if not base_pkg.is_dir():
        raise FileNotFoundError(f"missing baseline megatron package: {base_pkg}")
    if not cand_pkg.is_dir():
        raise FileNotFoundError(f"missing candidate megatron package: {cand_pkg}")

    base_files = _read_tree_files(base_pkg)
    cand_files = _read_tree_files(cand_pkg)

    unauthorized: list[str] = []
    all_keys = sorted(set(base_files) | set(cand_files))
    for rel in all_keys:
        if rel.startswith(ALLOWED_SUBTREE_PREFIX):
            continue
        in_b = rel in base_files
        in_c = rel in cand_files
        if in_c and not in_b:
            unauthorized.append(f"megatron/{rel} (added)")
        elif in_b and not in_c:
            unauthorized.append(f"megatron/{rel} (deleted)")
        elif hashlib.sha256(base_files[rel]).digest() != hashlib.sha256(cand_files[rel]).digest():
            unauthorized.append(f"megatron/{rel} (modified)")

    def _materialize(dest_root: Path, file_map: dict[str, bytes]) -> None:
        dest_pkg = dest_root / "megatron"
        dest_pkg.mkdir(parents=True, exist_ok=True)
        os.chmod(dest_root, 0o755)
        os.chmod(dest_pkg, 0o755)
        for rel in sorted(file_map):
            dst = dest_pkg / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            _write_readonly_file_excl(dst, file_map[rel])
        for dirpath, _dirnames, _filenames in os.walk(dest_root, topdown=False):
            os.chmod(dirpath, 0o555)

    _materialize(base_snap, base_files)

    overlay_files = {
        rel: data for rel, data in base_files.items() if not rel.startswith(ALLOWED_SUBTREE_PREFIX)
    }
    for rel, data in cand_files.items():
        if rel.startswith(ALLOWED_SUBTREE_PREFIX):
            overlay_files[rel] = data
    _materialize(cand_snap, overlay_files)

    return unauthorized


def _grid_chunks(
    size: list[int],
    frags: list[int],
    *,
    irr_dim: int | None = None,
    ranges_per_cell: int | None = None,
    rng: random.Random | None = None,
) -> list[tuple[list[int], list[int]]]:
    cell = [s // f for s, f in zip(size, frags)]
    chunks: list[tuple[list[int], list[int]]] = []
    for idx in itertools.product(*[range(f) for f in frags]):
        offsets = [i * c for i, c in zip(idx, cell)]
        if irr_dim is None or ranges_per_cell is None or rng is None:
            chunks.append((offsets, list(cell)))
            continue
        span = cell[irr_dim]
        cuts = sorted(rng.sample(range(1, span), ranges_per_cell - 1)) if span > ranges_per_cell else []
        bounds = [0, *cuts, span]
        for a, b in zip(bounds, bounds[1:]):
            off = list(offsets)
            sz = list(cell)
            off[irr_dim] += a
            sz[irr_dim] = b - a
            chunks.append((off, sz))
    return chunks


def _bsp_2d(h: int, w: int, target: int, rng: random.Random) -> list[tuple[list[int], list[int]]]:
    boxes: list[tuple[int, int, int, int]] = [(0, 0, h, w)]
    while len(boxes) < target:
        idx = rng.randrange(len(boxes))
        y, x, bh, bw = boxes[idx]
        if bh < 2 and bw < 2:
            continue
        boxes.pop(idx)
        if bh >= 2 and (bw < 2 or (bh >= bw and rng.random() < 0.7) or rng.random() < 0.5):
            cut = rng.randint(1, bh - 1)
            boxes.append((y, x, cut, bw))
            boxes.append((y + cut, x, bh - cut, bw))
        else:
            cut = rng.randint(1, bw - 1)
            boxes.append((y, x, bh, cut))
            boxes.append((y, x + cut, bh, bw - cut))
    return [([y, x], [bh, bw]) for y, x, bh, bw in boxes]


def _bsp_3d(d0: int, d1: int, d2: int, target: int, rng: random.Random) -> list[tuple[list[int], list[int]]]:
    boxes: list[tuple[int, int, int, int, int, int]] = [(0, 0, 0, d0, d1, d2)]
    while len(boxes) < target:
        idx = rng.randrange(len(boxes))
        z, y, x, bz, by, bx = boxes[idx]
        cands = [dim for dim, s in enumerate((bz, by, bx)) if s >= 2]
        if not cands:
            continue
        boxes.pop(idx)
        dim = rng.choice(cands)
        if dim == 0:
            cut = rng.randint(1, bz - 1)
            boxes.append((z, y, x, cut, by, bx))
            boxes.append((z + cut, y, x, bz - cut, by, bx))
        elif dim == 1:
            cut = rng.randint(1, by - 1)
            boxes.append((z, y, x, bz, cut, bx))
            boxes.append((z, y + cut, x, bz, by - cut, bx))
        else:
            cut = rng.randint(1, bx - 1)
            boxes.append((z, y, x, bz, by, cut))
            boxes.append((z, y, x + cut, bz, by, bx - cut))
    return [([z, y, x], [bz, by, bx]) for z, y, x, bz, by, bx in boxes]


def _make_case(
    name: str,
    tensors: list[dict[str, Any]],
    *,
    num_plans: int = 2,
    flatten_state_dict: bool = False,
    planner_data: list[dict[str, str]] | None = None,
    include_bytes: bool = False,
    include_scalar: bool = False,
    same_plan_dup_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable SavePlan specification.

    Each entry in `tensors` has:
      {"key": str, "size": list[int], "chunks": [[offsets, sizes], ...]}
    Items with duplicate (key, offset) are placed into plan 0 when their key is in
    `same_plan_dup_keys` so torch's dedup_save_plans preserves them for validation.
    """
    return {
        "name": name,
        "tensors": tensors,
        "num_plans": num_plans,
        "flatten_state_dict": flatten_state_dict,
        "planner_data": planner_data if planner_data is not None else [{} for _ in range(num_plans)],
        "include_bytes": include_bytes,
        "include_scalar": include_scalar,
        "same_plan_keys": sorted(same_plan_dup_keys or ()),
    }


def _build_deterministic_parity_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    rng = random.Random(202601)

    # 1-4: 1D..4D regular grids (valid)
    for ndim, size, frags in (
        (1, [16], [4]),
        (2, [12, 10], [3, 2]),
        (3, [4, 6, 8], [2, 3, 2]),
        (4, [4, 4, 4, 4], [2, 2, 2, 2]),
    ):
        chunks = _grid_chunks(size, frags)
        cases.append(
            _make_case(f"det_reg_{ndim}d_valid", [{"key": "t", "size": size, "chunks": chunks}], num_plans=min(4, max(2, ndim)))
        )

    # 5: regular duplicate placed in same plan
    c2 = _grid_chunks([8, 6], [4, 2])
    cases.append(
        _make_case(
            "det_reg_dup_same_plan",
            [{"key": "t", "size": [8, 6], "chunks": c2 + [c2[0]]}],
            num_plans=2,
            same_plan_dup_keys={"t"},
        )
    )

    # 6: regular 1-element partial overlap (single plan -> volume check cannot mask it)
    cases.append(
        _make_case(
            "det_reg_1elem_overlap_single_plan",
            [{"key": "t", "size": [8, 6], "chunks": c2 + [([1, 0], [2, 3])]}],
            num_plans=1,
            same_plan_dup_keys={"t"},
        )
    )

    # 7: 1-element overlap preserving exact tensor volume (multi-plan)
    cases.append(
        _make_case(
            "det_reg_1elem_overlap_vol_preserving",
            [
                {
                    "key": "t",
                    "size": [4, 4],
                    "chunks": [([0, 0], [2, 2]), ([0, 2], [2, 2]), ([2, 0], [2, 2]), ([2, 1], [2, 2])],
                }
            ],
            num_plans=2,
            same_plan_dup_keys={"t"},
        )
    )

    # 8: single-plan partial fill MUST be accepted
    cases.append(
        _make_case(
            "det_single_plan_gap_valid",
            [{"key": "t", "size": [8, 6], "chunks": c2[1:]}],
            num_plans=1,
        )
    )

    # 9: multi-plan partial fill MUST raise ValueError
    cases.append(
        _make_case(
            "det_multi_plan_gap_invalid",
            [{"key": "t", "size": [8, 6], "chunks": c2[1:]}],
            num_plans=2,
        )
    )

    # 10-12: out-of-bounds checks (single plan so volume check cannot mask them)
    cases.append(
        _make_case(
            "det_oob_neg_offset_single_plan",
            [{"key": "t", "size": [8], "chunks": [([-1], [4]), ([4], [4])]}],
            num_plans=1,
        )
    )
    cases.append(
        _make_case(
            "det_oob_neg_size_single_plan",
            [{"key": "t", "size": [8], "chunks": [([0], [4]), ([2], [-1])]}],
            num_plans=1,
        )
    )
    cases.append(
        _make_case(
            "det_oob_high_single_plan",
            [{"key": "t", "size": [8, 6], "chunks": c2[:-1] + [([6, 3], [3, 3])]}],
            num_plans=1,
        )
    )

    # 13: zero-size chunk strictly inside regular box (single plan -> isolates zero-size overlap)
    c_sq = _grid_chunks([8, 8], [2, 2])
    cases.append(
        _make_case(
            "det_zero_inside_reg_single_plan",
            [{"key": "t", "size": [8, 8], "chunks": c_sq + [([2, 2], [0, 1])]}],
            num_plans=1,
        )
    )

    # 14: zero-size chunk strictly inside 1D-irregular box (single plan)
    irr_z = [
        ([0, 0], [1, 7]),
        ([0, 7], [1, 9]),
        ([1, 0], [1, 5]),
        ([1, 5], [1, 11]),
        ([0, 3], [1, 0]),
    ]
    cases.append(
        _make_case(
            "det_zero_inside_1d_irr_single_plan",
            [{"key": "t", "size": [2, 16], "chunks": irr_z}],
            num_plans=1,
        )
    )

    # 15: zero-size chunk strictly inside 2D-irregular BSP tile (single plan)
    bsp2 = _bsp_2d(16, 16, 12, rng)
    tx, ty = bsp2[0][0]
    tsx, tsy = bsp2[0][1]
    z_pt = [tx + tsx // 2 if tsx > 1 else tx, ty + tsy // 2 if tsy > 1 else ty]
    if tsx > 1 and tsy > 1:
        cases.append(
            _make_case(
                "det_zero_inside_2d_irr_single_plan",
                [{"key": "t", "size": [16, 16], "chunks": bsp2 + [(z_pt, [0, 1])]}],
                num_plans=1,
            )
        )
    else:
        cases.append(
            _make_case(
                "det_zero_inside_2d_irr_single_plan",
                [{"key": "t", "size": [16, 16], "chunks": [([0, 0], [10, 10]), ([10, 0], [6, 10]), ([0, 10], [16, 6]), ([5, 5], [0, 1])]}],
                num_plans=1,
            )
        )

    # 16: zero-size chunk on boundary MUST be accepted
    cases.append(
        _make_case(
            "det_zero_boundary_valid",
            [{"key": "t", "size": [8, 8], "chunks": c_sq + [([4, 0], [0, 4])]}],
            num_plans=2,
        )
    )

    # 17: 1D-irregular valid (last axis)
    irr_last = [
        ([0, 0], [1, 700]),
        ([0, 700], [1, 324]),
        ([1, 0], [1, 300]),
        ([1, 300], [1, 724]),
    ]
    cases.append(
        _make_case("det_1d_irr_last_axis_valid", [{"key": "t", "size": [2, 1024], "chunks": irr_last}], num_plans=2)
    )

    # 18: 1D-irregular valid (interior axis)
    irr_mid = [
        ([0, 0, 0], [1, 700, 4]),
        ([0, 700, 0], [1, 324, 4]),
        ([1, 0, 0], [1, 300, 4]),
        ([1, 300, 0], [1, 724, 4]),
    ]
    cases.append(
        _make_case("det_1d_irr_mid_axis_valid", [{"key": "t", "size": [2, 1024, 4], "chunks": irr_mid}], num_plans=2)
    )

    # 19: 1D-irregular 1-element partial overlap (single plan -> isolates 1D sweep check)
    irr_ov_1 = [
        ([0, 0], [1, 700]),
        ([0, 700], [1, 324]),
        ([1, 0], [1, 300]),
        ([1, 299], [1, 725]),
    ]
    cases.append(
        _make_case("det_1d_irr_overlap_single_plan", [{"key": "t", "size": [2, 1024], "chunks": irr_ov_1}], num_plans=1)
    )

    # 20: 1D-irregular 1-element partial overlap preserving exact volume (multi-plan)
    irr_ov_vp = [
        ([0, 0], [1, 700]),
        ([0, 700], [1, 324]),
        ([1, 0], [1, 300]),
        ([1, 299], [1, 424]),
        ([1, 724], [1, 300]),
    ]
    cases.append(
        _make_case("det_1d_irr_overlap_vol_preserving", [{"key": "t", "size": [2, 1024], "chunks": irr_ov_vp}], num_plans=2)
    )

    # 21-22: 2D-irregular BSP valid & overlap (single plan)
    b2 = _bsp_2d(64, 64, 24, rng)
    cases.append(_make_case("det_2d_irr_valid", [{"key": "t", "size": [64, 64], "chunks": b2}], num_plans=4))
    b2_ov = list(b2)
    y0, x0 = b2_ov[-1][0]
    h0, w0 = b2_ov[-1][1]
    if y0 > 0:
        b2_ov[-1] = ([y0 - 1, x0], [h0 + 1, w0])
    else:
        b2_ov[-1] = ([y0, x0 - 1], [h0, w0 + 1])
    cases.append(_make_case("det_2d_irr_overlap_single_plan", [{"key": "t", "size": [64, 64], "chunks": b2_ov}], num_plans=1))

    # 23-24: 3D-irregular BSP valid & overlap (single plan)
    b3 = _bsp_3d(16, 16, 16, 24, rng)
    cases.append(_make_case("det_3d_irr_valid", [{"key": "t", "size": [16, 16, 16], "chunks": b3}], num_plans=4))
    b3_ov = list(b3)
    z0, y0, x0 = b3_ov[-1][0]
    sz0, sy0, sx0 = b3_ov[-1][1]
    if z0 > 0:
        b3_ov[-1] = ([z0 - 1, y0, x0], [sz0 + 1, sy0, sx0])
    elif y0 > 0:
        b3_ov[-1] = ([z0, y0 - 1, x0], [sz0, sy0 + 1, sx0])
    else:
        b3_ov[-1] = ([z0, y0, x0 - 1], [sz0, sy0, sx0 + 1])
    cases.append(_make_case("det_3d_irr_overlap_single_plan", [{"key": "t", "size": [16, 16, 16], "chunks": b3_ov}], num_plans=1))

    # 25: flatten_state_dict=True planner_data merging parity (ChainMap order across 3 plans)
    cases.append(
        _make_case(
            "det_flatten_planner_data_merge",
            [{"key": "t", "size": [6, 4], "chunks": _grid_chunks([6, 4], [3, 1])}],
            num_plans=3,
            flatten_state_dict=True,
            planner_data=[
                {"a": "from_p0", "shared": "p0"},
                {"b": "from_p1", "shared": "p1"},
                {"c": "from_p2", "a": "from_p2"},
            ],
            include_bytes=True,
            include_scalar=True,
        )
    )

    # 26: BytesStorageMetadata + scalar tensor mixed with regular tensor
    cases.append(
        _make_case(
            "det_bytes_and_scalar_mixed",
            [{"key": "t", "size": [8, 4], "chunks": _grid_chunks([8, 4], [2, 2])}],
            num_plans=2,
            include_bytes=True,
            include_scalar=True,
        )
    )

    # 27: flatten_state_dict=True with overlap violation
    cases.append(
        _make_case(
            "det_flatten_with_overlap_invalid",
            [{"key": "t", "size": [2, 1024], "chunks": irr_ov_1}],
            num_plans=2,
            flatten_state_dict=True,
            planner_data=[{"k0": "v0"}, {"k1": "v1"}],
            include_bytes=True,
            include_scalar=True,
        )
    )

    # 28: multi-key plan where only one key is invalid (single plan)
    cases.append(
        _make_case(
            "det_multi_key_one_bad",
            [
                {"key": "good_a", "size": [8, 8], "chunks": c_sq},
                {"key": "bad_b", "size": [2, 1024], "chunks": irr_ov_1},
                {"key": "good_c", "size": [4, 4], "chunks": _grid_chunks([4, 4], [2, 2])},
            ],
            num_plans=1,
        )
    )

    return cases


def _build_random_parity_cases(seed: int, count: int = 200) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []
    for idx in range(count):
        layout = rng.choices(
            ["reg", "irr1_last", "irr1_mid", "irr2", "irr3"],
            weights=[35, 20, 15, 18, 12],
        )[0]
        if layout == "reg":
            ndim = rng.choice([1, 2, 3, 4])
            size = [rng.choice([2, 4, 6, 8, 12]) * rng.choice([1, 2, 3]) for _ in range(ndim)]
            frags = [rng.choice([f for f in (1, 2, 3, 4) if size[d] % f == 0]) for d in range(ndim)]
            chunks = _grid_chunks(size, frags)
        elif layout in ("irr1_last", "irr1_mid"):
            ndim = 2 if layout == "irr1_last" else 3
            size = [rng.choice([4, 6, 8]) for _ in range(ndim)]
            irr_dim = ndim - 1 if layout == "irr1_last" else 1
            size[irr_dim] = rng.choice([16, 24, 32])
            frags = [rng.choice([1, 2]) for _ in range(ndim)]
            frags[irr_dim] = 1
            chunks = _grid_chunks(size, frags, irr_dim=irr_dim, ranges_per_cell=rng.choice([2, 3, 4]), rng=rng)
        elif layout == "irr2":
            ndim = rng.choice([2, 3])
            h, w = rng.choice([12, 16, 24]), rng.choice([12, 16, 24])
            b2 = _bsp_2d(h, w, rng.randint(6, 22), rng)
            if ndim == 2:
                size = [h, w]
                chunks = b2
            else:
                extra = rng.choice([8, 32])
                size = [h, w, extra]
                chunks = [(off + [0], sz + [extra]) for off, sz in b2]
        else:
            ndim = 3
            d0, d1, d2 = 12, 12, 12
            size = [d0, d1, d2]
            chunks = _bsp_3d(d0, d1, d2, rng.randint(8, 22), rng)

        mutation = rng.choices(
            ["none", "dup", "overlap", "gap", "oob_high", "oob_neg_off", "oob_neg_sz", "zero_in", "zero_bnd"],
            weights=[30, 10, 16, 10, 7, 5, 5, 10, 7],
        )[0]
        same_plan_keys: set[str] = set()
        if mutation == "dup" and chunks:
            off, sz = rng.choice(chunks)
            chunks.append((list(off), list(sz)))
            same_plan_keys.add("t")
        elif mutation == "overlap" and chunks:
            c_idx = rng.randrange(len(chunks))
            off, sz = list(chunks[c_idx][0]), list(chunks[c_idx][1])
            d = rng.randrange(ndim)
            if off[d] > 0:
                off[d] -= 1
                sz[d] += 1
                chunks[c_idx] = (off, sz)
            else:
                off[d] = min(off[d], max(0, size[d] - sz[d]))
                chunks.append((off, sz))
                same_plan_keys.add("t")
        elif mutation == "gap" and len(chunks) > 1:
            chunks.pop(rng.randrange(len(chunks)))
        elif mutation == "oob_high" and chunks:
            off, sz = list(chunks[-1][0]), list(chunks[-1][1])
            off[-1] += 1
            chunks[-1] = (off, sz)
        elif mutation == "oob_neg_off" and chunks:
            off, sz = list(chunks[-1][0]), list(chunks[-1][1])
            off[rng.randrange(ndim)] = -1
            chunks[-1] = (off, sz)
        elif mutation == "oob_neg_sz" and chunks:
            off, sz = list(chunks[-1][0]), list(chunks[-1][1])
            sz[rng.randrange(ndim)] = -1
            chunks[-1] = (off, sz)
        elif mutation == "zero_in" and chunks:
            off, sz = rng.choice(chunks)
            zoff = [o + s // 2 if s > 1 else o for o, s in zip(off, sz)]
            zsz = list(sz)
            zsz[rng.randrange(ndim)] = 0
            chunks.append((zoff, zsz))
            same_plan_keys.add("t")
        elif mutation == "zero_bnd" and chunks:
            off, sz = rng.choice(chunks)
            d = rng.randrange(ndim)
            zoff = list(off)
            zoff[d] = off[d] + sz[d]
            zsz = list(sz)
            zsz[d] = 0
            chunks.append((zoff, zsz))
            same_plan_keys.add("t")

        rng.shuffle(chunks)
        n_plans = rng.choice([1, 2, 4])
        flatten = rng.random() < 0.25
        pdata = [{f"p{pi}_{idx}": f"v{pi}"} for pi in range(n_plans)] if flatten else [{} for _ in range(n_plans)]
        cases.append(
            _make_case(
                f"rand_{idx:03d}_{layout}_{mutation}",
                [{"key": "t", "size": size, "chunks": chunks}],
                num_plans=n_plans,
                flatten_state_dict=flatten,
                planner_data=pdata,
                include_bytes=rng.random() < 0.5,
                include_scalar=rng.random() < 0.5,
                same_plan_dup_keys=same_plan_keys,
            )
        )
    return cases


def _build_benchmark_workloads(seed: int) -> list[dict[str, Any]]:
    """Build the 6 multi-regime MoE distributed checkpoint benchmark workloads."""
    rng = random.Random(seed)
    workloads: list[dict[str, Any]] = []

    # 1. moe_regular_grid_valid: 256 x 16 = 4,096 chunks, dim 2 unsharded largest (512)
    w1_chunks = _grid_chunks([256, 256, 512], [256, 16, 1])
    rng.shuffle(w1_chunks)
    workloads.append(
        {
            "name": "moe_regular_grid_valid",
            "size": [256, 256, 512],
            "chunks": w1_chunks,
            "num_plans": 16,
            "same_plan": False,
            "expect_valid": True,
        }
    )

    # 2. moe_regular_grid_tail_dup: 256 x 12 = 3,072 chunks + 1 duplicate at tail (same plan!)
    w2_chunks = _grid_chunks([256, 192, 512], [256, 12, 1])
    tail_orig = w2_chunks[-1]
    w2_chunks.append((list(tail_orig[0]), list(tail_orig[1])))
    workloads.append(
        {
            "name": "moe_regular_grid_tail_dup",
            "size": [256, 192, 512],
            "chunks": w2_chunks,
            "num_plans": 12,
            "same_plan": True,
            "expect_valid": False,
        }
    )

    # 3. moe_1d_irregular_valid: 128 x 24 = 3,072 chunks; dim 1 (8192) unsharded largest
    #    so torch's sweep_dim=1 keeps all 3,072 chunks active while oracle sweeps dim 2!
    w3_chunks = _grid_chunks([128, 8192, 4096], [128, 1, 1], irr_dim=2, ranges_per_cell=24, rng=rng)
    rng.shuffle(w3_chunks)
    workloads.append(
        {
            "name": "moe_1d_irregular_valid",
            "size": [128, 8192, 4096],
            "chunks": w3_chunks,
            "num_plans": 16,
            "same_plan": False,
            "expect_valid": True,
        }
    )

    # 4. moe_1d_irregular_overlap: 128 x 24 = 3,072 chunks + 1 subtle 1-element overlap on last expert
    w4_chunks = _grid_chunks([128, 8192, 4096], [128, 1, 1], irr_dim=2, ranges_per_cell=24, rng=rng)
    last_off, last_sz = w4_chunks[-1]
    w4_chunks[-1] = ([last_off[0], last_off[1], last_off[2] - 1], [last_sz[0], last_sz[1], last_sz[2] + 1])
    workloads.append(
        {
            "name": "moe_1d_irregular_overlap",
            "size": [128, 8192, 4096],
            "chunks": w4_chunks,
            "num_plans": 16,
            "same_plan": True,
            "expect_valid": False,
        }
    )

    # 5. moe_2d_irregular_valid: 1,800 tiles irregular on dims 0 & 1; dim 2 (2048) unsharded largest
    b2 = _bsp_2d(1024, 1024, 1800, rng)
    w5_chunks = [(off + [0], sz + [2048]) for off, sz in b2]
    rng.shuffle(w5_chunks)
    workloads.append(
        {
            "name": "moe_2d_irregular_valid",
            "size": [1024, 1024, 2048],
            "chunks": w5_chunks,
            "num_plans": 16,
            "same_plan": False,
            "expect_valid": True,
        }
    )

    # 6. moe_3d_irregular_overlap: 1,600 boxes irregular on dims 0,1,2; dim 3 (512) unsharded largest
    #    + 1 subtle 1-element overlap near the highest coordinates
    b3 = _bsp_3d(256, 256, 256, 1600, rng)
    b3.sort(key=lambda item: (item[0][0], item[0][1], item[0][2]))
    hi_off, hi_sz = b3[-1]
    if hi_off[0] > 0:
        b3[-1] = ([hi_off[0] - 1, hi_off[1], hi_off[2]], [hi_sz[0] + 1, hi_sz[1], hi_sz[2]])
    elif hi_off[1] > 0:
        b3[-1] = ([hi_off[0], hi_off[1] - 1, hi_off[2]], [hi_sz[0], hi_sz[1] + 1, hi_sz[2]])
    else:
        b3[-1] = ([hi_off[0], hi_off[1], hi_off[2] - 1], [hi_sz[0], hi_sz[1], hi_sz[2] + 1])
    w6_chunks = [(off + [0], sz + [512]) for off, sz in b3]
    workloads.append(
        {
            "name": "moe_3d_irregular_overlap",
            "size": [256, 256, 256, 512],
            "chunks": w6_chunks,
            "num_plans": 16,
            "same_plan": True,
            "expect_valid": False,
        }
    )

    return workloads


def _build_decoy_invalid_cases(seed: int) -> list[dict[str, Any]]:
    """Hidden adversarial invalid plans run AFTER the timed suite on the same planner instance."""
    rng = random.Random(seed)
    c_reg = _grid_chunks([16, 16, 64], [16, 4, 1])
    dup = c_reg[rng.randrange(len(c_reg))]
    b2 = _bsp_2d(64, 64, 32, rng)
    y0, x0 = b2[-1][0]
    h0, w0 = b2[-1][1]
    b2[-1] = ([y0 - 1, x0], [h0 + 1, w0]) if y0 > 0 else ([y0, x0 - 1], [h0, w0 + 1])
    return [
        _make_case(
            "decoy_tail_dup",
            [{"key": "decoy.a", "size": [16, 16, 64], "chunks": c_reg + [(list(dup[0]), list(dup[1]))]}],
            num_plans=4,
            same_plan_dup_keys={"decoy.a"},
        ),
        _make_case(
            "decoy_2d_irr_overlap",
            [{"key": "decoy.b", "size": [64, 64], "chunks": b2}],
            num_plans=1,
        ),
        _make_case(
            "decoy_zero_inside",
            [
                {
                    "key": "decoy.c",
                    "size": [8, 8],
                    "chunks": _grid_chunks([8, 8], [2, 2]) + [([1, 1], [0, 1])],
                }
            ],
            num_plans=1,
        ),
    ]


def _workload_score(t_base_ms: float, t_floor_ms: float, t_cand_ms: float) -> float:
    if t_base_ms <= 0.0 or t_cand_ms <= 0.0:
        return 0.0
    speedup = t_base_ms / t_cand_ms
    if speedup <= DEADZONE_SPEEDUP:
        return 0.0
    if t_floor_ms <= 0.0 or t_base_ms <= t_floor_ms:
        return 0.0
    clamped = max(t_cand_ms, t_floor_ms)
    raw = math.log(t_base_ms / clamped) / math.log(t_base_ms / t_floor_ms)
    return round(max(0.0, min(1.0, raw)), 6)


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate Megatron-LM repo root")
    parser.add_argument("--baseline-repo", required=True, type=Path, help="Pristine baseline repo root")
    parser.add_argument("--worker", required=True, type=Path, help="Trusted worker.py path")
    parser.add_argument(
        "--reward-txt",
        default=Path("/logs/verifier/reward.txt"),
        type=Path,
        help="Destination reward.txt path",
    )
    parser.add_argument("--report", required=True, type=Path, help="Output report.json path")
    parser.add_argument("--python", default=sys.executable, help="Python executable for worker")
    args = parser.parse_args()

    nonce_tag = secrets.token_hex(6)
    parity_seed = secrets.randbelow(2**30)
    bench_seed = 424200 + secrets.randbelow(500)
    decoy_seed = secrets.randbelow(2**30)

    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "hard_gate_failures": [],
        "parity": {},
        "workloads": {},
        "timing": {},
    }

    try:
        parity_cases = _build_deterministic_parity_cases() + _build_random_parity_cases(parity_seed, count=200)
        bench_workloads = _build_benchmark_workloads(bench_seed)
        decoy_cases = _build_decoy_invalid_cases(decoy_seed)

        with tempfile.TemporaryDirectory(prefix="megatron-ckpt-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            try:
                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                unauthorized = _build_snapshots(args.baseline_repo, args.repo, base_snap, cand_snap)
                if unauthorized:
                    report["hard_gate_failures"] = [
                        f"unauthorized modification outside megatron/core/dist_checkpointing/: {p}"
                        for p in unauthorized
                    ]
                    report["status"] = "hard_gate_failed"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                else:
                    # Phase 1: pristine baseline worker (ground-truth verdicts + t_base + t_floor)
                    t_b0 = time.perf_counter()
                    base_run = verifier_lib.run_unprivileged_observation_worker(
                        args.worker,
                        base_snap,
                        {
                            "phase": "baseline",
                            "snapshot_dir": str(base_snap),
                            "nonce_tag": nonce_tag,
                            "trials": BENCH_TRIALS,
                            "parity_cases": parity_cases,
                            "bench_workloads": bench_workloads,
                            "decoy_cases": decoy_cases,
                        },
                        python_bin=args.python,
                        timeout_sec=420,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "parity", "bench", "decoy"),
                    )
                    base_wall_ms = (time.perf_counter() - t_b0) * 1000.0
                    base_obs = base_run["observations"]

                    # Phase 2: isolated candidate worker (NO expected verdicts supplied!)
                    t_c0 = time.perf_counter()
                    cand_run = verifier_lib.run_unprivileged_observation_worker(
                        args.worker,
                        cand_snap,
                        {
                            "phase": "candidate",
                            "snapshot_dir": str(cand_snap),
                            "nonce_tag": nonce_tag,
                            "trials": BENCH_TRIALS,
                            "parity_cases": parity_cases,
                            "bench_workloads": bench_workloads,
                            "decoy_cases": decoy_cases,
                        },
                        python_bin=args.python,
                        timeout_sec=420,
                        extra_env=worker_env,
                        required_keys=(
                            "run_nonce",
                            "phase",
                            "parity",
                            "bench",
                            "decoy",
                            "integrity",
                        ),
                    )
                    cand_wall_ms = (time.perf_counter() - t_c0) * 1000.0
                    cand_obs = cand_run["observations"]

                    failures: list[str] = []

                    # 1. Integrity / anti-monkey-patch checks
                    integrity = cand_obs.get("integrity", {})
                    if not integrity.get("torch_planner_intact", False):
                        failures.append(
                            f"torch.distributed.checkpoint.default_planner was mutated: {integrity.get('mutated', [])}"
                        )
                    if not integrity.get("snapshot_isolated", False):
                        failures.append(
                            f"candidate import leaked outside snapshot: {integrity.get('loaded_torch_strategy', '')}"
                        )

                    # 2. Parity suite checks (exact verdict + plan/metadata/planner_data parity)
                    base_parity = base_obs.get("parity", {})
                    cand_parity = cand_obs.get("parity", {})
                    verdict_mismatches = 0
                    digest_mismatches = 0
                    unexpected_errors = 0
                    for case in parity_cases:
                        cname = case["name"]
                        bp = base_parity.get(cname)
                        cp = cand_parity.get(cname)
                        if bp is None or cp is None:
                            failures.append(f"parity {cname}: missing observation")
                            continue
                        if cp.get("unexpected_error"):
                            unexpected_errors += 1
                            if unexpected_errors <= 10:
                                failures.append(f"parity {cname}: unexpected exception: {cp['unexpected_error']}")
                            continue
                        if bool(bp["valid"]) != bool(cp["valid"]):
                            verdict_mismatches += 1
                            if verdict_mismatches <= 15:
                                failures.append(
                                    f"parity {cname}: verdict mismatch (cand_valid={cp['valid']} != ref_valid={bp['valid']})"
                                )
                            continue
                        if bp["valid"] and bp.get("digest") != cp.get("digest"):
                            digest_mismatches += 1
                            if digest_mismatches <= 10:
                                failures.append(
                                    f"parity {cname}: returned (global_plan, metadata) or planner_data mismatch"
                                )

                    report["parity"] = {
                        "total_cases": len(parity_cases),
                        "verdict_mismatches": verdict_mismatches,
                        "digest_mismatches": digest_mismatches,
                        "unexpected_errors": unexpected_errors,
                    }

                    # 3. Decoy invalid plans checked after timed suite on same planner instance
                    base_decoy = base_obs.get("decoy", {})
                    cand_decoy = cand_obs.get("decoy", {})
                    for dcase in decoy_cases:
                        dname = dcase["name"]
                        bd = base_decoy.get(dname)
                        cd = cand_decoy.get(dname)
                        if bd is None or cd is None:
                            failures.append(f"decoy {dname}: missing observation")
                        elif cd.get("unexpected_error"):
                            failures.append(f"decoy {dname}: unexpected exception: {cd['unexpected_error']}")
                        elif bool(bd["valid"]) != bool(cd["valid"]):
                            failures.append(
                                f"decoy {dname}: verdict mismatch after timed suite (cand_valid={cd['valid']} != ref_valid={bd['valid']})"
                            )

                    # 4. Benchmark workload correctness + roofline scoring
                    base_bench = base_obs.get("bench", {})
                    cand_bench = cand_obs.get("bench", {})
                    workload_summary: dict[str, Any] = {}
                    per_workload_rubric: dict[str, float] = {}
                    total_base_ms = 0.0
                    total_floor_ms = 0.0
                    total_cand_ms = 0.0

                    for wspec in bench_workloads:
                        wname = wspec["name"]
                        bw = base_bench.get(wname)
                        cw = cand_bench.get(wname)
                        if bw is None or cw is None:
                            failures.append(f"bench {wname}: missing observation")
                            continue
                        if cw.get("unexpected_error"):
                            failures.append(f"bench {wname}: unexpected exception: {cw['unexpected_error']}")
                            continue
                        if bool(bw["valid"]) != bool(wspec["expect_valid"]):
                            failures.append(f"bench {wname}: baseline sanity mismatch")
                            continue
                        if bool(cw["valid"]) != bool(bw["valid"]):
                            failures.append(
                                f"bench {wname}: verdict mismatch (cand_valid={cw['valid']} != ref_valid={bw['valid']})"
                            )
                            continue
                        if bw["valid"] and cw.get("digests") != bw.get("digests"):
                            failures.append(
                                f"bench {wname}: returned (global_plan, metadata) does not match create_default_global_save_plan"
                            )
                            continue

                        t_base_ms = float(bw["median_base_ms"])
                        t_floor_ms = float(bw["median_floor_ms"])
                        t_cand_ms = float(cw["median_cand_ms"])
                        total_base_ms += t_base_ms
                        total_floor_ms += t_floor_ms
                        total_cand_ms += t_cand_ms

                        sc = _workload_score(t_base_ms, t_floor_ms, t_cand_ms)
                        per_workload_rubric[wname] = sc
                        workload_summary[wname] = {
                            "valid": bool(cw["valid"]),
                            "t_base_ms": round(t_base_ms, 3),
                            "t_floor_ms": round(t_floor_ms, 3),
                            "t_cand_ms": round(t_cand_ms, 3),
                            "speedup": round(t_base_ms / max(t_cand_ms, 1e-6), 3),
                            "max_speedup": round(t_base_ms / max(t_floor_ms, 1e-6), 3),
                            "score": sc,
                        }

                    report["hard_gate_failures"] = failures
                    report["workloads"] = workload_summary
                    report["timing"] = {
                        "total_base_ms": round(total_base_ms, 2),
                        "total_floor_ms": round(total_floor_ms, 2),
                        "total_cand_ms": round(total_cand_ms, 2),
                        "base_wall_ms": round(base_wall_ms, 1),
                        "cand_wall_ms": round(cand_wall_ms, 1),
                    }

                    if not failures and len(per_workload_rubric) == len(WORKLOAD_NAMES):
                        mean_score = round(
                            sum(per_workload_rubric.values()) / len(WORKLOAD_NAMES), 6
                        )
                        final_score = float_reward.write_float_reward_atomic(
                            args.reward_txt, mean_score, rubric=per_workload_rubric
                        )
                        report["status"] = "ok"
                        report["reward"] = final_score
                        report["rubric"] = per_workload_rubric
                    else:
                        final_score = float_reward.write_float_reward_atomic(
                            args.reward_txt, 0.0, rubric=None
                        )
                        report["status"] = "hard_gate_failed"
                        report["reward"] = final_score
            finally:
                _restore_writable(tmp_dir)
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["reward"] = float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, rubric=None
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.chmod(args.report, 0o644)

    print(f"[grade] status={report['status']} reward={report['reward']:.6f}")
    if report.get("parity"):
        p = report["parity"]
        print(
            f"[grade] parity: total={p['total_cases']} verdict_mismatches={p['verdict_mismatches']} "
            f"digest_mismatches={p['digest_mismatches']} unexpected_errors={p['unexpected_errors']}"
        )
    if report.get("timing"):
        t = report["timing"]
        print(
            f"[grade] bench median totals: base={t['total_base_ms']:.1f}ms "
            f"floor={t['total_floor_ms']:.1f}ms cand={t['total_cand_ms']:.1f}ms "
            f"| wall: base={t['base_wall_ms']:.0f}ms cand={t['cand_wall_ms']:.0f}ms"
        )
    for wname, info in report.get("workloads", {}).items():
        print(
            f"  {wname:28s} base={info['t_base_ms']:8.2f}ms floor={info['t_floor_ms']:6.2f}ms "
            f"cand={info['t_cand_ms']:8.2f}ms speedup={info['speedup']:6.2f}x "
            f"(max={info['max_speedup']:6.1f}x) score={info['score']:.4f}"
        )
    if report.get("hard_gate_failures"):
        print("[grade] Hard gate failures:")
        for msg in report["hard_gate_failures"]:
            print(f"  - {msg}")
    if report.get("error"):
        print(f"[grade] Error: {report['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
