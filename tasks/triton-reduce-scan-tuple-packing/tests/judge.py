#!/usr/bin/env python3
"""Trusted root-side behavioral judge for triton-reduce-scan-tuple-packing."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from functools import cache
from pathlib import Path
import pwd
import random
import re
import secrets
import stat
import subprocess
import sys
import tempfile
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from isolation import (  # noqa: E402
    copy_file_nofollow,
    copy_tree_nofollow,
    rmtree_nofollow,
    terminate_agent_processes,
)
from reward import sanitize_verifier_log_dir as _sanitize_reward_log_dir  # noqa: E402
from reward import write_reward_atomic  # noqa: E402
import gpu_executor  # noqa: E402

WORKSPACE = Path("/workspace/triton")
BUILD_DIR = WORKSPACE / "build" / "cmake.linux-x86_64-cpython-3.12"
LOG_DIR = Path("/logs/verifier")
REWARD_PATH = LOG_DIR / "reward.txt"
AGENT_USER = "agent"

# Standalone public-dialect MLIR fixtures (testing multi-tile reuse barriers,
# grouped inter-warp tuple packing, and bank-conflict-free swizzling).
MLIR_FIXTURES: dict[str, dict[str, Any]] = {
    "multi_tile_tuple_scan": {
        "passes": [
            "--allocate-shared-memory",
            "--convert-triton-gpu-to-llvm",
            "--convert-nv-gpu-to-llvm",
            "--canonicalize",
        ],
        "source": r"""
#tuple = #ttg.linear<{register = [[8, 0], [16, 0], [32, 0], [64, 0]], lane = [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4]], warp = [[4, 0], [0, 0]], block = []}>
!word = tensor<128x8xi32, #tuple>
!wide = tensor<128x8xi64, #tuple>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @multi_tile_tuple_scan(%a: !word, %b: !word, %c: !wide) -> (!word, !word, !wide) {
    %0:3 = "tt.scan"(%a, %b, %c) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%x0: i32, %x1: i32, %x2: i64, %y0: i32, %y1: i32, %y2: i64):
      %r0 = arith.addi %x0, %y0 : i32
      %r1 = arith.muli %x1, %y1 : i32
      %r2 = arith.addi %x2, %y2 : i64
      tt.scan.return %r0, %r1, %r2 : i32, i32, i64
    }) : (!word, !word, !wide) -> (!word, !word, !wide)
    tt.return %0#0, %0#1, %0#2 : !word, !word, !wide
  }
}
""".strip() + "\n",
    },
    "grouped_interwarp_packed_scan": {
        "passes": [
            "--allocate-shared-memory",
            "--convert-triton-gpu-to-llvm",
            "--canonicalize",
        ],
        "source": r"""
#grouped = #ttg.linear<{register = [[1, 0], [4, 0], [8, 0], [16, 0], [64, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], warp = [[2, 0], [32, 0]], block = []}>
!wide = tensor<128x32xi64, #grouped>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @grouped_interwarp_packed_scan(%a: !wide, %b: !wide) -> (!wide, !wide) {
    %0:2 = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i64, %a1: i64, %b0: i64, %b1: i64):
      %s0 = arith.addi %a0, %b0 : i64
      %s1 = arith.subi %b1, %a1 : i64
      tt.scan.return %s0, %s1 : i64, i64
    }) : (!wide, !wide) -> (!wide, !wide)
    tt.return %0#0, %0#1 : !wide, !wide
  }
}
""".strip() + "\n",
    },
    "grouped_interleaved_swizzle": {
        "passes": [
            "--allocate-shared-memory",
            "--convert-triton-gpu-to-llvm",
            "--canonicalize",
        ],
        "source": r"""
#grouped = #ttg.linear<{register = [[1, 0], [4, 0], [16, 0], [64, 0], [128, 0], [0, 1]], lane = [[0, 2], [8, 0], [0, 4], [0, 8], [0, 16]], warp = [[2, 0], [32, 0]], block = []}>
!wide = tensor<256x32xi64, #grouped>
!narrow = tensor<256x32xi16, #grouped>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @grouped_interleaved_swizzle(%a: !narrow, %b: !wide) -> (!narrow, !wide) {
    %0:2 = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i16, %a1: i64, %b0: i16, %b1: i64):
      %s0 = arith.addi %a0, %b0 : i16
      %s1 = arith.addi %b1, %a1 : i64
      tt.scan.return %s0, %s1 : i16, i64
    }) : (!narrow, !wide) -> (!narrow, !wide)
    tt.return %0#0, %0#1 : !narrow, !wide
  }
}
""".strip() + "\n",
    },
    "swizzle_asymmetric_vec": {
        "passes": [
            "--allocate-shared-memory-nv",
            "--convert-triton-gpu-to-llvm=ptx-version=88",
            "--canonicalize",
        ],
        "source": r"""
#src = #ttg.linear<{register = [], lane = [[0], [1], [2], [4], [8]], warp = [[16], [32]], block = []}>
#dst = #ttg.linear<{register = [[32]], lane = [[0], [1], [2], [4], [8]], warp = [[16], [0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @swizzle_asymmetric_vec(%arg0: tensor<64xf32, #src>) -> tensor<64xf32, #dst> {
    %0 = ttg.convert_layout %arg0 : tensor<64xf32, #src> -> tensor<64xf32, #dst>
    tt.return %0 : tensor<64xf32, #dst>
  }
}
""".strip() + "\n",
    },
    "swizzle_scratch_reuse_broadcast_lane": {
        "passes": [
            "--allocate-shared-memory-nv",
            "--convert-triton-gpu-to-llvm=ptx-version=88",
            "--canonicalize",
        ],
        "source": r"""
#src = #ttg.linear<{register = [[1], [2], [4], [32]], lane = [[0], [8], [16], [64], [128]], warp = [[256]], block = []}>
#dst = #ttg.linear<{register = [[1], [128], [256], [32]], lane = [[2], [4], [0], [8], [16]], warp = [[64]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @swizzle_scratch_reuse_broadcast_lane(%arg0: tensor<512xf16, #src>) {
    %0 = ttg.convert_layout %arg0 : tensor<512xf16, #src> -> tensor<512xf16, #dst>
    tt.return
  }
}
""".strip() + "\n",
    },
}


PUBLIC_KERNELS_SOURCE = r"""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl


@triton.jit
def first_valid_combine(a_v, a_r, a_x, a_c, b_v, b_r, b_x, b_c):
    take_a = (a_v & (~b_v)) | (a_v & b_v & (a_r < b_r))
    any_v = a_v | b_v
    return (
        any_v,
        tl.where(take_a, a_r, b_r),
        tl.where(take_a, a_x, b_x),
        tl.where(take_a, a_c, b_c),
    )


@triton.jit
def reduce_4field_kernel(
    valid_ptr, row_ptr, val_ptr, col_ptr,
    ov_ptr, orow_ptr, oval_ptr, ocol_ptr,
    N: tl.constexpr,
):
    offs = tl.arange(0, N)
    v = tl.load(valid_ptr + offs) != 0
    r = tl.load(row_ptr + offs)
    x = tl.load(val_ptr + offs)
    c = tl.load(col_ptr + offs)
    rv, rr, rx, rc = tl.reduce((v, r, x, c), axis=0, combine_fn=first_valid_combine)
    tl.store(ov_ptr, rv.to(tl.int8))
    tl.store(orow_ptr, rr)
    tl.store(oval_ptr, rx)
    tl.store(ocol_ptr, rc)


@triton.jit
def mixed_sum_xor_combine(a0, a1, a2, a3, b0, b1, b2, b3):
    return a0 + b0, a1 + b1, a2 + b2, a3 ^ b3


@triton.jit
def reduce_mixed_kernel(
    p0, p1, p2, p3, o0, o1, o2, o3, N: tl.constexpr,
):
    offs = tl.arange(0, N)
    x0 = tl.load(p0 + offs)
    x1 = tl.load(p1 + offs)
    x2 = tl.load(p2 + offs)
    x3 = tl.load(p3 + offs)
    r0, r1, r2, r3 = tl.reduce((x0, x1, x2, x3), axis=0, combine_fn=mixed_sum_xor_combine)
    tl.store(o0, r0)
    tl.store(o1, r1)
    tl.store(o2, r2)
    tl.store(o3, r3)


@triton.jit
def sum3_combine(a0, a1, a2, b0, b1, b2):
    return a0 + b0, a1 + b1, a2 + b2


@triton.jit
def reduce_3xi64_kernel(a_ptr, b_ptr, c_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    c = tl.load(c_ptr + offs)
    ra, rb, rc = tl.reduce((a, b, c), axis=0, combine_fn=sum3_combine)
    tl.store(out_ptr + 0, ra)
    tl.store(out_ptr + 1, rb)
    tl.store(out_ptr + 2, rc)


@triton.jit
def affine_combine(a_m, a_b, b_m, b_b):
    return a_m * b_m, b_m * a_b + b_b


@triton.jit
def scan_2xi64_kernel(m_ptr, b_ptr, om_ptr, ob_ptr, N: tl.constexpr, REVERSE: tl.constexpr):
    offs = tl.arange(0, N)
    m = tl.load(m_ptr + offs)
    b = tl.load(b_ptr + offs)
    rm, rb = tl.associative_scan((m, b), axis=0, combine_fn=affine_combine, reverse=REVERSE)
    tl.store(om_ptr + offs, rm)
    tl.store(ob_ptr + offs, rb)


@gluon.jit
def sum2_combine(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@gluon.jit
def reduce_2d_wide_kernel(a_ptr, b_ptr, oa_ptr, ob_ptr, M: ttgl.constexpr, N: ttgl.constexpr):
    # Each lane owns four adjacent i32 columns. All four warps reduce rows.
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [8, 4], [4, 1], [1, 0])
    rows = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, layout))[:, None]
    cols = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, layout))
    offsets = rows * N + cols[None, :]
    a = ttgl.load(a_ptr + offsets)
    b = ttgl.load(b_ptr + offsets)
    ra, rb = ttgl.reduce((a, b), axis=0, combine_fn=sum2_combine)
    ttgl.store(oa_ptr + cols, ra)
    ttgl.store(ob_ptr + cols, rb)


@gluon.jit
def gluon_noncomm_combine(a0, a1, b0, b1):
    return a0 * b0, b0.to(a1.dtype) * a1 + b1


@gluon.jit
def gluon_multi_tile_combine(a0, a1, a2, b0, b1, b2):
    return a0 + b0, a1 * b1, a2 + b2


@gluon.jit
def gluon_multi_tile_tuple_scan_kernel(
    a_ptr, b_ptr, c_ptr, oa_ptr, ob_ptr, oc_ptr,
    M: ttgl.constexpr, N: ttgl.constexpr,
    LAYOUT: ttgl.constexpr,
):
    rows = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, LAYOUT))[:, None]
    cols = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, LAYOUT))[None, :]
    offsets = rows * N + cols
    a = ttgl.load(a_ptr + offsets)
    b = ttgl.load(b_ptr + offsets)
    c = ttgl.load(c_ptr + offsets)
    ra, rb, rc = ttgl.associative_scan(
        (a, b, c), axis=0, combine_fn=gluon_multi_tile_combine, reverse=True,
    )
    ttgl.store(oa_ptr + offsets, ra)
    ttgl.store(ob_ptr + offsets, rb)
    ttgl.store(oc_ptr + offsets, rc)


@gluon.jit
def gluon_grouped_scan_kernel(
    x_ptr, y_ptr, ox_ptr, oy_ptr,
    M: ttgl.constexpr, N: ttgl.constexpr,
    LAYOUT: ttgl.constexpr, REVERSE: ttgl.constexpr,
):
    rows = ttgl.arange(0, M, layout=ttgl.SliceLayout(1, LAYOUT))[:, None]
    cols = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, LAYOUT))[None, :]
    offs = rows * N + cols
    x = ttgl.load(x_ptr + offs)
    y = ttgl.load(y_ptr + offs)
    rx, ry = ttgl.associative_scan((x, y), axis=0, combine_fn=gluon_noncomm_combine, reverse=REVERSE)
    ttgl.store(ox_ptr + offs, rx)
    ttgl.store(oy_ptr + offs, ry)
""".lstrip()


def _generate_inputs_and_expected(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    params: dict[str, Any] = {}
    expected: dict[str, Any] = {}

    # 1. 4-field mixed-width tuple reduce (i1, i16, i32, i16), N=128
    N1 = 128
    valid = [0] * N1
    first_idx = rng.randint(35, 90)
    second_idx = rng.randint(first_idx + 1, N1 - 1)
    valid[first_idx] = 1
    valid[second_idx] = 1
    row = [rng.randint(-15000, 15000) for _ in range(N1)]
    val = [rng.randint(-1_000_000, 1_000_000) for _ in range(N1)]
    col = [rng.randint(-15000, 15000) for _ in range(N1)]
    if row[first_idx] == row[second_idx]:
        row[second_idx] += 1
    winner = first_idx if row[first_idx] < row[second_idx] else second_idx
    params["reduce_4field"] = {"valid": valid, "row": row, "val": val, "col": col}
    expected["reduce_4field"] = [1, row[winner], val[winner], col[winner]]

    # 2. 4-field mixed-width (i8, f16, f32, i8), N=256, num_warps=8
    N2 = 256
    # Keep sum(abs(x0)) <= 100 so signed i8 intermediate sums can never overflow in any tree order.
    x0 = [0] * N2
    for idx in rng.sample(range(N2), 64):
        x0[idx] = rng.choice([-1, 1])
    x1 = [float(rng.randint(-4, 4)) for _ in range(N2)]
    x2 = [float(rng.randint(-200, 200)) for _ in range(N2)]
    x3 = [rng.randint(-128, 127) for _ in range(N2)]
    xor_val = 0
    for item in x3:
        xor_val ^= (item & 0xFF)
    if xor_val >= 128:
        xor_val -= 256
    params["reduce_mixed"] = {"x0": x0, "x1": x1, "x2": x2, "x3": x3}
    expected["reduce_mixed"] = [sum(x0), sum(x1), sum(x2), xor_val]

    # 3. 3-field i64 reduce, N=128
    N3 = 128
    a3 = [rng.randint(-10**11, 10**11) for _ in range(N3)]
    b3 = [rng.randint(-10**11, 10**11) for _ in range(N3)]
    c3 = [rng.randint(-10**11, 10**11) for _ in range(N3)]
    params["reduce_3xi64"] = {"a": a3, "b": b3, "c": c3}
    expected["reduce_3xi64"] = [sum(a3), sum(b3), sum(c3)]

    # 4. 2-field i64 forward & reverse affine scan, N=256
    for rev_key, rev_flag in (("scan_2xi64_fwd", False), ("scan_2xi64_rev", True)):
        Ns = 256
        m = [rng.choice([-1, 1]) for _ in range(Ns)]
        b = [rng.randint(-5000, 5000) for _ in range(Ns)]
        ref_m = [0] * Ns
        ref_b = [0] * Ns
        order = list(range(Ns - 1, -1, -1)) if rev_flag else list(range(Ns))
        cm, cb = 1, 0
        for idx in order:
            cm, cb = cm * m[idx], m[idx] * cb + b[idx]
            ref_m[idx] = cm
            ref_b[idx] = cb
        params[rev_key] = {"m": m, "b": b}
        expected[rev_key] = {"om": ref_m, "ob": ref_b}

    # 5. 2D wide tuple reduce (M=128, N=16 -> 128-bit saturated per field)
    M5, N5 = 128, 16
    a5 = [rng.randint(-100, 100) for _ in range(M5 * N5)]
    b5 = [rng.randint(-100, 100) for _ in range(M5 * N5)]
    params["reduce_2d_wide"] = {"M": M5, "N": N5, "a": a5, "b": b5}
    expected["reduce_2d_wide"] = {
        "oa": [sum(a5[col::N5]) for col in range(N5)],
        "ob": [sum(b5[col::N5]) for col in range(N5)],
    }

    # A three-operand, reverse multi-tile scan reuses shared scratch between rounds.
    M6, N6 = 128, 8
    repeated_scans = []
    for _ in range(3):
        a6 = [rng.randint(-300, 300) for _ in range(M6 * N6)]
        b6 = [rng.choice([-1, 1]) for _ in range(M6 * N6)]
        c6 = [rng.randint(-3000, 3000) for _ in range(M6 * N6)]
        ref_a = [0] * (M6 * N6)
        ref_b = [0] * (M6 * N6)
        ref_c = [0] * (M6 * N6)
        for column in range(N6):
            total_a = 0
            total_b = 1
            total_c = 0
            for row_index in range(M6 - 1, -1, -1):
                position = row_index * N6 + column
                total_a += a6[position]
                total_b *= b6[position]
                total_c += c6[position]
                ref_a[position] = total_a
                ref_b[position] = total_b
                ref_c[position] = total_c
        repeated_scans.append({"a": a6, "b": b6, "c": c6})
        expected[f"multi_tile_tuple_scan_launch_{len(repeated_scans)}"] = {
            "a": ref_a, "b": ref_b, "c": ref_c,
        }
    params["multi_tile_tuple_scan"] = {"M": M6, "N": N6, "launches": repeated_scans}

    # 6. Gluon grouped multi-segment scans (associative, non-commutative affine combine)
    gluon_shapes = [
        ("gluon_grouped_one", 128, 32, False),
        ("gluon_grouped_two_rev", 128, 64, True),
        ("gluon_grouped_interleaved", 256, 32, False),
    ]
    for name, M_g, N_g, rev_g in gluon_shapes:
        grouped_inputs = []
        grouped_expected = []
        for _ in range(3):
            gx = [rng.choice([-1, 1]) for _ in range(M_g * N_g)]
            gy = [rng.randint(-1000, 1000) for _ in range(M_g * N_g)]
            ref_x = [0] * (M_g * N_g)
            ref_y = [0] * (M_g * N_g)
            order = list(range(M_g - 1, -1, -1)) if rev_g else list(range(M_g))
            for col_i in range(N_g):
                first = True
                ax, ay = 1, 0
                for row_i in order:
                    pos = row_i * N_g + col_i
                    bx, by = gx[pos], gy[pos]
                    if first:
                        ax, ay = bx, by
                        first = False
                    else:
                        ax, ay = ax * bx, bx * ay + by
                    ref_x[pos] = ax
                    ref_y[pos] = ay
            grouped_inputs.append({"x": gx, "y": gy})
            grouped_expected.append({"ox": ref_x, "oy": ref_y})
        params[name] = grouped_inputs
        expected[name] = grouped_expected

    return params, expected


def _stage_worker_scripts(work_root: Path) -> Path:
    """Copy the compiler and Landlock helper to a root-owned path accessible to the agent UID."""
    work_root.chmod(0o755)
    bin_dir = work_root / "bin"
    bin_dir.mkdir(mode=0o700)
    for name in ("isolation.py", "worker.py"):
        copy_file_nofollow(TESTS_DIR / name, bin_dir / name, mode=0o444)
    bin_dir.chmod(0o555)
    return bin_dir


def _compiler_plan() -> dict[str, Any]:
    pointer_fields = {
        "valid_ptr": "*i8", "row_ptr": "*i16", "val_ptr": "*i32", "col_ptr": "*i16",
        "ov_ptr": "*i8", "orow_ptr": "*i16", "oval_ptr": "*i32", "ocol_ptr": "*i16",
    }
    specs: list[dict[str, Any]] = []

    def add(
        key: str,
        function: str,
        signature: dict[str, str],
        constexprs: dict[str, Any],
        num_warps: int,
        *,
        source: str = "triton",
        layout: str | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "key": key,
            "function": function,
            "signature": signature,
            "constexprs": constexprs,
            "num_warps": num_warps,
            "source": source,
        }
        if layout is not None:
            item["layout"] = layout
        specs.append(item)

    for num_warps in (1, 2, 4, 8):
        add(f"reduce_4field/nw{num_warps}", "reduce_4field_kernel", pointer_fields, {"N": 128}, num_warps)

    add(
        "reduce_mixed/nw8", "reduce_mixed_kernel",
        {"p0": "*i8", "p1": "*fp16", "p2": "*fp32", "p3": "*i8",
         "o0": "*i8", "o1": "*fp16", "o2": "*fp32", "o3": "*i8"},
        {"N": 256}, 8,
    )
    add(
        "reduce_3xi64/nw4", "reduce_3xi64_kernel",
        {"a_ptr": "*i64", "b_ptr": "*i64", "c_ptr": "*i64", "out_ptr": "*i64"},
        {"N": 128}, 4,
    )

    scan_signature = {"m_ptr": "*i64", "b_ptr": "*i64", "om_ptr": "*i64", "ob_ptr": "*i64"}
    for direction, reverse in (("fwd", False), ("rev", True)):
        for num_warps in (1, 2, 4, 8):
            add(
                f"scan_2xi64_{direction}/nw{num_warps}", "scan_2xi64_kernel",
                scan_signature, {"N": 256, "REVERSE": reverse}, num_warps,
            )

    add(
        "reduce_2d_wide/nw4", "reduce_2d_wide_kernel",
        {"a_ptr": "*i32", "b_ptr": "*i32", "oa_ptr": "*i32", "ob_ptr": "*i32"},
        {"M": 128, "N": 16}, 4, source="gluon",
    )
    grouped_signature = {"x_ptr": "*i64", "y_ptr": "*i64", "ox_ptr": "*i64", "oy_ptr": "*i64"}
    grouped_variants = (
        ("gluon_grouped_one", "grouped_one", 128, 32, False, "*i64", "*i64"),
        ("gluon_grouped_two_rev", "grouped_two", 128, 64, True, "*i64", "*i64"),
        ("gluon_grouped_interleaved", "grouped_interleaved", 256, 32, False, "*i16", "*i64"),
    )
    for name, layout, m, n, reverse, x_type, y_type in grouped_variants:
        # The output pointers must retain each field's element width.  In the
        # mixed-width interleaved case, keeping the default i64 output type
        # causes Triton to emit b64 stores into an i16 output allocation,
        # producing four packed-looking int16 values from one logical result.
        signature = dict(grouped_signature, x_ptr=x_type, y_ptr=y_type, ox_ptr=x_type, oy_ptr=y_type)
        add(
            f"{name}/nw4", "gluon_grouped_scan_kernel", signature,
            {"M": m, "N": n, "REVERSE": reverse}, 4, source="gluon", layout=layout,
        )
    add(
        "multi_tile_tuple_scan/nw4", "gluon_multi_tile_tuple_scan_kernel",
        {"a_ptr": "*i32", "b_ptr": "*i32", "c_ptr": "*i64",
         "oa_ptr": "*i32", "ob_ptr": "*i32", "oc_ptr": "*i64"},
        {"M": 128, "N": 8}, 4, source="gluon", layout="multi_tile_tuple_scan",
    )
    return {"kernel_source": PUBLIC_KERNELS_SOURCE, "kernels": specs}


def _read_file_nofollow(path: Path, limit: int) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"compiler bundle is not a single-link regular file: {path.name}")
        if info.st_size > limit:
            raise ValueError("compiler bundle exceeds its byte limit")
        blocks = []
        remaining = limit + 1
        while remaining:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            blocks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(blocks)
        if len(data) > limit:
            raise ValueError("compiler bundle exceeds its byte limit")
        return data
    finally:
        os.close(descriptor)


def _validate_compiler_bundle(bundle: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    if bundle.get("schema_version") != 1 or not isinstance(bundle.get("kernels"), dict):
        raise ValueError("compiler bundle has an unsupported schema")
    expected = {item["key"]: item for item in plan["kernels"]}
    if set(bundle["kernels"]) != set(expected):
        raise ValueError("compiler bundle kernel set does not match the root plan")
    for key, specification in expected.items():
        targets = bundle["kernels"][key]
        if not isinstance(targets, dict) or set(targets) != {"live", "sm80"}:
            raise ValueError(f"compiler bundle has incomplete targets for {key}")
        expected_parameters = len(specification["signature"])
        for target_name, item in targets.items():
            if not isinstance(item, dict) or item.get("num_warps") != specification["num_warps"]:
                raise ValueError(f"compiler bundle has invalid launch metadata for {key}/{target_name}")
            entry_name, parameter_count = gpu_executor.inspect_ptx_entry(item.get("ptx"))
            if entry_name != item.get("entry") or parameter_count != expected_parameters + 2:
                raise ValueError(
                    f"compiler PTX entry signature mismatch for {key}/{target_name}: "
                    f"PTX entry={entry_name!r}, metadata entry={item.get('entry')!r}, "
                    f"parameters={parameter_count}, expected={expected_parameters + 2}"
                )
            shared = item.get("shared_bytes")
            if type(shared) is not int or shared < 0:
                raise ValueError(f"compiler bundle has invalid shared-memory metadata for {key}/{target_name}")
            if item.get("parameters") != parameter_count:
                raise ValueError(f"compiler bundle parameter metadata mismatch for {key}/{target_name}")
            for scratch_field in ("global_scratch_bytes", "profile_scratch_bytes"):
                if type(item.get(scratch_field)) is not int or item[scratch_field] < 0:
                    raise ValueError(f"compiler bundle has invalid {scratch_field} for {key}/{target_name}")
            try:
                _ptx_metrics(item["ptx"])
            except ValueError as exc:
                raise ValueError(f"invalid PTX for {key}/{target_name}: {exc}") from exc
    return expected


def _typed_values(values: list[Any], dtype: str) -> dict[str, Any]:
    return {"kind": "pointer", "dtype": dtype, "values": values}


def _launch_from_bundle(
    bundle: dict[str, Any], key: str, arguments: list[dict[str, Any]], captures: list[dict[str, Any]],
    *, grid: list[int] = [1, 1, 1], block: list[int] | None = None,
) -> dict[str, Any]:
    target = bundle["kernels"][key]["live"]
    num_warps = int(target["num_warps"])
    global_scratch = int(target.get("global_scratch_bytes", 0))
    profile_scratch = int(target.get("profile_scratch_bytes", 0))
    all_arguments = [*arguments]
    for scratch_size in (global_scratch, profile_scratch):
        all_arguments.append(_typed_values([0] * scratch_size if scratch_size else [0], "i8"))
        if scratch_size == 0:
            all_arguments[-1]["kind"] = "scalar"
    return {
        "id": key,
        "ptx": target["ptx"],
        "entry": target["entry"],
        "grid": grid,
        "block": block or [num_warps * 32, 1, 1],
        "dynamic_shared_bytes": int(target.get("shared_bytes", 0)),
        "shared_bytes": int(target.get("shared_bytes", 0)),
        "arch": int(bundle.get("live_arch", {}).get("arch", 90)),
        "arguments": all_arguments,
        "captures": captures,
    }


def _execute_compiled_gpu(bundle: dict[str, Any], params: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Build clean Stage-B driver launches from root-owned inputs and PTX only."""
    launches: list[dict[str, Any]] = []
    output: dict[str, Any] = {"cases": {}}

    def output_buffer(dtype: str, count: int, values: list[Any] | None = None) -> dict[str, Any]:
        return _typed_values(list(values) if values is not None else [0] * count, dtype)

    def capture(argument: int, name: str, count: int) -> dict[str, Any]:
        return {"argument": argument, "name": name, "indices": list(range(count))}

    # Tuple reduction uses the two-field output buffer layout from the public kernel.
    c1 = params["reduce_4field"]
    out1 = [output_buffer("i8", 1), output_buffer("i16", 1), output_buffer("i32", 1), output_buffer("i16", 1)]
    args1 = [
        _typed_values(c1["valid"], "i8"), _typed_values(c1["row"], "i16"),
        _typed_values(c1["val"], "i32"), _typed_values(c1["col"], "i16"), *out1,
    ]
    launches.append(_launch_from_bundle(bundle, "reduce_4field/nw4", args1, [capture(4, "reduce_4field_valid", 1), capture(5, "reduce_4field_row", 1), capture(6, "reduce_4field_val", 1), capture(7, "reduce_4field_col", 1)]))
    output["cases"]["reduce_4field"] = {}
    # Single-warp and two-warp reductions use fresh output buffers and the same unseen inputs.
    out1_nw1 = [output_buffer("i8", 1), output_buffer("i16", 1), output_buffer("i32", 1), output_buffer("i16", 1)]
    args1_nw1 = args1[:4] + out1_nw1
    launches.append(_launch_from_bundle(bundle, "reduce_4field/nw1", args1_nw1, [capture(4, "reduce_4field_nw1_valid", 1), capture(5, "reduce_4field_nw1_row", 1), capture(6, "reduce_4field_nw1_val", 1), capture(7, "reduce_4field_nw1_col", 1)]))
    out1_nw2 = [output_buffer("i8", 1), output_buffer("i16", 1), output_buffer("i32", 1), output_buffer("i16", 1)]
    args1_nw2 = args1[:4] + out1_nw2
    launches.append(_launch_from_bundle(bundle, "reduce_4field/nw2", args1_nw2, [capture(4, "reduce_4field_nw2_valid", 1), capture(5, "reduce_4field_nw2_row", 1), capture(6, "reduce_4field_nw2_val", 1), capture(7, "reduce_4field_nw2_col", 1)]))

    c2 = params["reduce_mixed"]
    outputs2 = [output_buffer("i8", 1), output_buffer("f16", 1), output_buffer("f32", 1), output_buffer("i8", 1)]
    launches.append(_launch_from_bundle(bundle, "reduce_mixed/nw8", [_typed_values(c2["x0"], "i8"), _typed_values(c2["x1"], "f16"), _typed_values(c2["x2"], "f32"), _typed_values(c2["x3"], "i8"), *outputs2], [capture(4, "reduce_mixed_0", 1), capture(5, "reduce_mixed_1", 1), capture(6, "reduce_mixed_2", 1), capture(7, "reduce_mixed_3", 1)]))
    c3 = params["reduce_3xi64"]
    out3 = output_buffer("i64", 3)
    launches.append(_launch_from_bundle(bundle, "reduce_3xi64/nw4", [_typed_values(c3["a"], "i64"), _typed_values(c3["b"], "i64"), _typed_values(c3["c"], "i64"), out3], [capture(3, "reduce_3xi64", 3)]))

    c5 = params["reduce_2d_wide"]
    out5a, out5b = output_buffer("i32", c5["N"]), output_buffer("i32", c5["N"])
    launches.append(_launch_from_bundle(bundle, "reduce_2d_wide/nw4", [_typed_values(c5["a"], "i32"), _typed_values(c5["b"], "i32"), out5a, out5b], [capture(2, "reduce_2d_wide_a", c5["N"]), capture(3, "reduce_2d_wide_b", c5["N"])]))

    for direction, reverse in (("fwd", False), ("rev", True)):
        case = params[f"scan_2xi64_{direction}"]
        om = output_buffer("i64", len(case["m"]), [-9223372036854775808] * len(case["m"]))
        ob = output_buffer("i64", len(case["b"]), [-9223372036854775808] * len(case["b"]))
        args = [_typed_values(case["m"], "i64"), _typed_values(case["b"], "i64"), om, ob]
        launches.append(_launch_from_bundle(bundle, f"scan_2xi64_{direction}/nw4", args, [capture(2, f"scan_{direction}_om", len(case["m"])), capture(3, f"scan_{direction}_ob", len(case["b"]))]))
        case_output = {}
        output["cases"][f"scan_2xi64_{direction}"] = case_output
        for num_warps in (1, 2, 8):
            om_variant = output_buffer("i64", len(case["m"]), [-9223372036854775808] * len(case["m"]))
            ob_variant = output_buffer("i64", len(case["b"]), [-9223372036854775808] * len(case["b"]))
            launches.append(_launch_from_bundle(
                bundle,
                f"scan_2xi64_{direction}/nw{num_warps}",
                [args[0], args[1], om_variant, ob_variant],
                [capture(2, f"scan_{direction}_nw{num_warps}_om", len(case["m"])),
                 capture(3, f"scan_{direction}_nw{num_warps}_ob", len(case["b"]))],
            ))
        case_output["num_warps_8"] = {}

    grouped_dtypes = (
        ("gluon_grouped_one", "i64"),
        ("gluon_grouped_two_rev", "i64"),
        ("gluon_grouped_interleaved", "i16"),
    )
    for name, x_dtype in grouped_dtypes:
        x_sentinel = -32768 if x_dtype == "i16" else -9223372036854775808
        for index, values in enumerate(params[name], 1):
            count = len(values["x"])
            launches.append(_launch_from_bundle(
                bundle, f"{name}/nw4",
                [
                    _typed_values(values["x"], x_dtype), _typed_values(values["y"], "i64"),
                    output_buffer(x_dtype, count, [x_sentinel] * count),
                    output_buffer("i64", count, [-9223372036854775808] * count),
                ],
                [capture(2, "ox", count), capture(3, "oy", count)],
            ) | {"id": f"{name}/nw4/{index}"})
        output["cases"][name] = {}

    # Three fresh multi-round launches exercise shared scratch reuse on the live GPU.
    multi = params["multi_tile_tuple_scan"]
    multi_outputs = []
    for index, values in enumerate(multi["launches"], 1):
        count = multi["M"] * multi["N"]
        oa = output_buffer("i32", count, [-2147483648] * count)
        ob = output_buffer("i32", count, [-2147483648] * count)
        oc = output_buffer("i64", count, [-9223372036854775808] * count)
        arguments = [
            _typed_values(values["a"], "i32"), _typed_values(values["b"], "i32"), _typed_values(values["c"], "i64"),
            oa, ob, oc,
        ]
        launch = _launch_from_bundle(bundle, "multi_tile_tuple_scan/nw4", arguments, [capture(3, f"multi_{index}_a", count), capture(4, f"multi_{index}_b", count), capture(5, f"multi_{index}_c", count)])
        launch["id"] = f"multi_tile_tuple_scan/nw4/{index}"
        launches.append(launch)
        multi_outputs.append(expected[f"multi_tile_tuple_scan_launch_{index}"])
    output["cases"]["multi_tile_tuple_scan_runtime"] = {"launches": multi_outputs}

    # The remaining numerical cases are checked from the clean executor's result keys.
    output["cases"]["reduce_mixed"] = {}
    output["cases"]["reduce_3xi64"] = {}
    output["cases"]["reduce_2d_wide"] = {}
    raw_input = {"launches": launches}
    return {"executor_input": raw_input, "expected_shape": output}


def _observations_from_executor(bundle: dict[str, Any], params: dict[str, Any], expected: dict[str, Any], mlir: dict[str, Any]) -> dict[str, Any]:
    launch_plan = _execute_compiled_gpu(bundle, params, expected)
    request = json.dumps(launch_plan["executor_input"], allow_nan=False).encode("utf-8")
    executor = [sys.executable, "-I", "-B", str(TESTS_DIR / "gpu_executor.py")]
    proc = subprocess.run(executor, input=request, capture_output=True, check=False, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"trusted GPU executor failed: {proc.stderr[-1600:].decode(errors='replace')}")
    response = json.loads(proc.stdout)
    results = response.get("results")
    if not isinstance(results, dict):
        raise RuntimeError("trusted GPU executor returned no results")
    shape = launch_plan["expected_shape"]
    cases = shape["cases"]
    r = {name: value for launch_result in results.values() for name, value in launch_result.items()}
    cases["reduce_4field"]["out"] = [r["reduce_4field_valid"][0], r["reduce_4field_row"][0], r["reduce_4field_val"][0], r["reduce_4field_col"][0]]
    cases["reduce_4field"]["single_warp_out"] = [r["reduce_4field_nw1_valid"][0], r["reduce_4field_nw1_row"][0], r["reduce_4field_nw1_val"][0], r["reduce_4field_nw1_col"][0]]
    cases["reduce_4field"]["num_warps_2_out"] = [r["reduce_4field_nw2_valid"][0], r["reduce_4field_nw2_row"][0], r["reduce_4field_nw2_val"][0], r["reduce_4field_nw2_col"][0]]
    cases["reduce_mixed"]["out"] = [r["reduce_mixed_0"][0], r["reduce_mixed_1"][0], r["reduce_mixed_2"][0], r["reduce_mixed_3"][0]]
    cases["reduce_3xi64"]["out"] = r["reduce_3xi64"]
    cases["reduce_2d_wide"]["oa"] = r["reduce_2d_wide_a"]
    cases["reduce_2d_wide"]["ob"] = r["reduce_2d_wide_b"]
    for direction in ("fwd", "rev"):
        cases[f"scan_2xi64_{direction}"]["om"] = r[f"scan_{direction}_om"]
        cases[f"scan_2xi64_{direction}"]["ob"] = r[f"scan_{direction}_ob"]
        cases[f"scan_2xi64_{direction}"]["single_warp"] = {
            "om": r[f"scan_{direction}_nw1_om"], "ob": r[f"scan_{direction}_nw1_ob"],
        }
        cases[f"scan_2xi64_{direction}"]["num_warps_2"] = {
            "om": r[f"scan_{direction}_nw2_om"], "ob": r[f"scan_{direction}_nw2_ob"],
        }
        cases[f"scan_2xi64_{direction}"]["num_warps_8"] = {
            "om": r[f"scan_{direction}_nw8_om"], "ob": r[f"scan_{direction}_nw8_ob"],
        }
    for name in ("gluon_grouped_one", "gluon_grouped_two_rev", "gluon_grouped_interleaved"):
        cases[name]["launches"] = [results[f"{name}/nw4/{index}"] for index in range(1, 4)]
    repeated_actual = []
    for index in range(1, 4):
        actual = {
            "a": r[f"multi_{index}_a"], "b": r[f"multi_{index}_b"], "c": r[f"multi_{index}_c"],
        }
        expected_multi = expected[f"multi_tile_tuple_scan_launch_{index}"]
        if f"multi_{index}_a" not in r:
            raise RuntimeError(f"trusted executor result keys missing multi_{index}_a: {sorted(r)[:80]}")
        if actual != expected_multi:
            raise RuntimeError(f"multi-tile launch {index} numerical mismatch")
        repeated_actual.append(actual)
    cases["multi_tile_tuple_scan_runtime"]["launches"] = repeated_actual
    for case_name, observation_name in (
        ("reduce_4field", "reduce_4field/nw4"),
        ("reduce_mixed", "reduce_mixed/nw8"),
        ("reduce_3xi64", "reduce_3xi64/nw4"),
        ("scan_2xi64_fwd", "scan_2xi64_fwd/nw4"),
        ("scan_2xi64_rev", "scan_2xi64_rev/nw4"),
        ("reduce_2d_wide", "reduce_2d_wide/nw4"),
        ("gluon_grouped_one", "gluon_grouped_one/nw4"),
        ("gluon_grouped_two_rev", "gluon_grouped_two_rev/nw4"),
        ("gluon_grouped_interleaved", "gluon_grouped_interleaved/nw4"),
    ):
        cases[case_name]["live_ptx"] = bundle["kernels"][observation_name]["live"]["ptx"]
        cases[case_name]["sm80_ptx"] = bundle["kernels"][observation_name]["sm80"]["ptx"]
    cases["reduce_4field"]["live_ptx"] = bundle["kernels"]["reduce_4field/nw4"]["live"]["ptx"]
    cases["reduce_4field"]["sm80_ptx"] = bundle["kernels"]["reduce_4field/nw4"]["sm80"]["ptx"]
    cases["reduce_4field"]["single_warp_ptx"] = bundle["kernels"]["reduce_4field/nw1"]["live"]["ptx"]
    cases["reduce_4field"]["single_warp_sm80_ptx"] = bundle["kernels"]["reduce_4field/nw1"]["sm80"]["ptx"]
    cases["reduce_4field"]["num_warps_2_ptx"] = bundle["kernels"]["reduce_4field/nw2"]["live"]["ptx"]
    cases["reduce_4field"]["num_warps_2_sm80_ptx"] = bundle["kernels"]["reduce_4field/nw2"]["sm80"]["ptx"]
    cases["reduce_4field"]["num_warps_8_ptx"] = bundle["kernels"]["reduce_4field/nw8"]["live"]["ptx"]
    cases["reduce_4field"]["num_warps_8_sm80_ptx"] = bundle["kernels"]["reduce_4field/nw8"]["sm80"]["ptx"]
    cases["scan_2xi64_fwd"]["single_warp_ptx"] = bundle["kernels"]["scan_2xi64_fwd/nw1"]["live"]["ptx"]
    cases["scan_2xi64_fwd"]["single_warp_sm80_ptx"] = bundle["kernels"]["scan_2xi64_fwd/nw1"]["sm80"]["ptx"]
    for direction in ("fwd", "rev"):
        cases[f"scan_2xi64_{direction}"]["num_warps_2_ptx"] = bundle["kernels"][f"scan_2xi64_{direction}/nw2"]["live"]["ptx"]
        cases[f"scan_2xi64_{direction}"]["num_warps_2_sm80_ptx"] = bundle["kernels"][f"scan_2xi64_{direction}/nw2"]["sm80"]["ptx"]
        cases[f"scan_2xi64_{direction}"]["num_warps_8_ptx"] = bundle["kernels"][f"scan_2xi64_{direction}/nw8"]["live"]["ptx"]
        cases[f"scan_2xi64_{direction}"]["num_warps_8_sm80_ptx"] = bundle["kernels"][f"scan_2xi64_{direction}/nw8"]["sm80"]["ptx"]
    cases["multi_tile_tuple_scan_runtime"]["live_ptx"] = bundle["kernels"]["multi_tile_tuple_scan/nw4"]["live"]["ptx"]
    cases["multi_tile_tuple_scan_runtime"]["sm80_ptx"] = bundle["kernels"]["multi_tile_tuple_scan/nw4"]["sm80"]["ptx"]
    return {
        "run_nonce": "trusted-stage-b",
        "triton_file": "trusted-stage-a-compiler-only",
        "landlock": {"enforced": True, "stage_b_clean": True},
        "device_name": "CUDA Driver API device 0",
        "device_capability": None,
        "peak_vram_mib": None,
        "cases": cases,
        "mlir": mlir,
        "compiler_bundle": bundle,
    }


def _grade_compiler_bundle_before_execution(
    bundle: dict[str, Any], params: dict[str, Any], expected: dict[str, Any], mlir: dict[str, Any],
) -> None:
    cases: dict[str, Any] = {}
    compiler_keys = (
        ("reduce_4field", "reduce_4field/nw4", "out"),
        ("reduce_mixed", "reduce_mixed/nw8", "out"),
        ("reduce_3xi64", "reduce_3xi64/nw4", "out"),
        ("scan_2xi64_fwd", "scan_2xi64_fwd/nw4", None),
        ("scan_2xi64_rev", "scan_2xi64_rev/nw4", None),
        ("reduce_2d_wide", "reduce_2d_wide/nw4", None),
    )
    for case_name, compiler_key, _ in compiler_keys:
        cases[case_name] = {
            "live_ptx": bundle["kernels"][compiler_key]["live"]["ptx"],
            "sm80_ptx": bundle["kernels"][compiler_key]["sm80"]["ptx"],
        }
    cases["reduce_4field"].update({
        "out": expected["reduce_4field"],
        "single_warp_out": expected["reduce_4field"],
        "num_warps_2_out": expected["reduce_4field"],
        "single_warp_ptx": bundle["kernels"]["reduce_4field/nw1"]["live"]["ptx"],
        "single_warp_sm80_ptx": bundle["kernels"]["reduce_4field/nw1"]["sm80"]["ptx"],
        "num_warps_2_ptx": bundle["kernels"]["reduce_4field/nw2"]["live"]["ptx"],
        "num_warps_2_sm80_ptx": bundle["kernels"]["reduce_4field/nw2"]["sm80"]["ptx"],
        "num_warps_8_ptx": bundle["kernels"]["reduce_4field/nw8"]["live"]["ptx"],
        "num_warps_8_sm80_ptx": bundle["kernels"]["reduce_4field/nw8"]["sm80"]["ptx"],
    })
    cases["reduce_mixed"]["out"] = expected["reduce_mixed"]
    cases["reduce_3xi64"]["out"] = expected["reduce_3xi64"]
    for direction in ("fwd", "rev"):
        cases[f"scan_2xi64_{direction}"].update(expected[f"scan_2xi64_{direction}"])
        cases[f"scan_2xi64_{direction}"].update({
            "num_warps_2_ptx": bundle["kernels"][f"scan_2xi64_{direction}/nw2"]["live"]["ptx"],
            "num_warps_2_sm80_ptx": bundle["kernels"][f"scan_2xi64_{direction}/nw2"]["sm80"]["ptx"],
            "num_warps_8_ptx": bundle["kernels"][f"scan_2xi64_{direction}/nw8"]["live"]["ptx"],
            "num_warps_8_sm80_ptx": bundle["kernels"][f"scan_2xi64_{direction}/nw8"]["sm80"]["ptx"],
        })
        if direction == "fwd":
            cases[f"scan_2xi64_fwd"]["single_warp"] = expected["scan_2xi64_fwd"]
            cases["scan_2xi64_fwd"].update({
                "num_warps_2": expected["scan_2xi64_fwd"],
                "num_warps_8": expected["scan_2xi64_fwd"],
                "single_warp_ptx": bundle["kernels"]["scan_2xi64_fwd/nw1"]["live"]["ptx"],
                "single_warp_sm80_ptx": bundle["kernels"]["scan_2xi64_fwd/nw1"]["sm80"]["ptx"],
            })
        else:
            cases["scan_2xi64_rev"]["num_warps_8"] = expected["scan_2xi64_rev"]
    cases["reduce_2d_wide"].update(expected["reduce_2d_wide"])
    for name in ("gluon_grouped_one", "gluon_grouped_two_rev", "gluon_grouped_interleaved"):
        cases[name] = {
            "live_ptx": bundle["kernels"][f"{name}/nw4"]["live"]["ptx"],
        }
    observations = {
        "run_nonce": "trusted-stage-b",
        "triton_file": "trusted-stage-a-compiler-only",
        "landlock": {"enforced": True, "stage_b_clean": True},
        "cases": cases,
    }
    errors = grade_observations(
        observations,
        expected,
        expected_nonce="trusted-stage-b",
        expected_snapshot_prefix="trusted-stage-a-compiler-only",
        mlir=mlir,
        check_numerics=False,
    )
    if errors:
        raise ValueError("compiler bundle failed PTX/MLIR grading before execution: " + "; ".join(errors))


def _run_compiler_as_agent(
    agent_uid: int,
    agent_gid: int,
    bin_dir: Path,
    snapshot: Path,
    plan_path: Path,
    output_dir: Path,
    compiler_tmp: Path,
) -> None:
    launcher = """
import glob, os, sys
sys.path.insert(0, sys.argv[1])
from isolation import apply_landlock_readonly
devices = [path for pattern in ("/dev/nvidia*", "/dev/nvidiactl", "/dev/nvidia-uvm*", "/dev/nvidia-caps/*", "/dev/dri/*") for path in glob.glob(pattern)]
devices += [path for path in ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/shm") if os.path.exists(path)]
apply_landlock_readonly(
    read_paths=[sys.argv[2], sys.argv[3], "/opt/venv", "/opt/triton-home", "/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys", "/run"],
    write_paths=[sys.argv[4], sys.argv[5], "/dev/shm", "/run/nvidia-persistenced", "/proc/self"],
    device_ioctl_paths=devices,
    require=True,
)
os.execv("/opt/venv/bin/python3", ["python3", "-I", "-B", sys.argv[6], "--plan", sys.argv[7], "--output", sys.argv[8]])
""".strip()
    clean_env = [
        "PATH=/opt/venv/bin:/usr/bin:/bin",
        f"HOME={compiler_tmp}",
        f"TMPDIR={compiler_tmp}",
        f"TRITON_CACHE_DIR={compiler_tmp / 'triton-cache'}",
        f"TRITON_DUMP_DIR={compiler_tmp / 'triton-dump'}",
        "TRITON_OFFLINE_BUILD=1",
        f"VERIFIER_SNAPSHOT={snapshot}",
        "PYTHONNOUSERSITE=1",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    command = [
        "setpriv", f"--reuid={agent_uid}", f"--regid={agent_gid}", "--clear-groups", "--no-new-privs",
        "env", "-i", *clean_env, "/usr/bin/python3.12", "-I", "-B", "-S", "-c", launcher,
        str(bin_dir), str(snapshot), str(plan_path.parent), str(output_dir), str(compiler_tmp),
        str(bin_dir / "worker.py"), str(plan_path), str(output_dir / "compiler-bundle.json"),
    ]
    proc = subprocess.run(command, cwd=compiler_tmp, text=True, capture_output=True, timeout=2400, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"untrusted compiler subprocess failed (rc={proc.returncode}): "
            f"stdout={proc.stdout[-800:]!r} stderr={proc.stderr[-1600:]!r}"
        )


def _run_offline_ninja_as_agent(agent_uid: int, agent_gid: int, bin_dir: Path) -> None:
    """Run offline incremental ninja rebuild as unprivileged agent under Landlock."""
    helper = """
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from isolation import apply_landlock_readonly
apply_landlock_readonly(
    read_paths=["/workspace/triton", "/opt/venv", "/opt/triton-home", "/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys"],
    write_paths=["/workspace/triton/build", "/workspace/triton/python/triton/_C", "/tmp"],
    device_ioctl_paths=["/dev/null", "/dev/zero", "/dev/urandom"],
    require=True,
)
rc = subprocess.call(
    ["/opt/venv/bin/ninja", "-C", sys.argv[2], "-j", "8", "triton", "triton-opt"],
)
raise SystemExit(rc)
""".strip()

    clean_env = [
        "PATH=/opt/venv/bin:/usr/bin:/bin",
        "HOME=/home/agent",
        "TMPDIR=/tmp",
        "TRITON_HOME=/opt/triton-home",
        "TRITON_OFFLINE_BUILD=1",
        "TRITON_BUILD_WITH_CLANG_LLD=1",
        "TRITON_BUILD_PROTON=OFF",
        "TRITON_PARALLEL_LINK_JOBS=4",
    ]
    cmd = [
        "setpriv",
        f"--reuid={agent_uid}",
        f"--regid={agent_gid}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        *clean_env,
        "/usr/bin/python3.12",
        "-I",
        "-B",
        "-S",
        "-c",
        helper,
        str(bin_dir),
        str(BUILD_DIR),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=2400, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"offline ninja rebuild failed (rc={proc.returncode}): "
            f"stdout={proc.stdout[-800:]!r} stderr={proc.stderr[-800:]!r}"
        )


def _snapshot_triton_runtime(snap_root: Path) -> Path:
    """Create a root-owned read-only snapshot of Triton Python package, _C, NVIDIA backend, and triton-opt."""
    py_dst = snap_root / "python" / "triton"
    copy_tree_nofollow(
        WORKSPACE / "python" / "triton",
        py_dst,
        ignore_names=(".git", "__pycache__", ".pytest_cache", "triton.egg-info"),
        ignore_rel_paths=(
            "backends/nvidia",
            "backends/amd",
            "language/extra/cuda",
            "language/extra/hip",
            "tools/extra/cuda",
            "tools/extra/hip",
        ),
        preserve_exec=True,
        strict=True,
    )

    # Temporarily relax parent dirs in snapshot to attach canonical backend trees.
    rel_mounts = [
        (WORKSPACE / "third_party" / "nvidia" / "backend", py_dst / "backends" / "nvidia", (".git", "__pycache__", ".pytest_cache")),
        (WORKSPACE / "third_party" / "nvidia" / "language" / "cuda", py_dst / "language" / "extra" / "cuda", (".git", "__pycache__", ".pytest_cache")),
        (WORKSPACE / "third_party" / "nvidia" / "tools" / "cuda", py_dst / "tools" / "extra" / "cuda", (".git", "__pycache__", ".pytest_cache")),
        (WORKSPACE / "third_party" / "amd" / "backend", py_dst / "backends" / "amd", (".git", "__pycache__", ".pytest_cache", "lib", "codegen")),
        (WORKSPACE / "third_party" / "amd" / "language" / "hip", py_dst / "language" / "extra" / "hip", (".git", "__pycache__", ".pytest_cache")),
        (WORKSPACE / "third_party" / "amd" / "tools" / "hip", py_dst / "tools" / "extra" / "hip", (".git", "__pycache__", ".pytest_cache")),
    ]
    parents_to_relock: list[Path] = []
    for src, dst, ig_names in rel_mounts:
        if not src.exists():
            continue
        cur = dst.parent
        chain: list[Path] = []
        while cur != snap_root and not cur.exists():
            chain.append(cur)
            cur = cur.parent
        os.chmod(cur, 0o755)
        parents_to_relock.append(cur)
        for missing in reversed(chain):
            missing.mkdir(mode=0o755)
            parents_to_relock.append(missing)
        copy_tree_nofollow(src, dst, ignore_names=ig_names, preserve_exec=True, strict=True)

    for d in reversed(parents_to_relock):
        os.chmod(d, 0o555)

    libtriton = py_dst / "_C" / "libtriton.so"
    if not libtriton.is_file():
        raise RuntimeError(f"missing compiled extension in snapshot: {libtriton}")

    triton_opt_dst = snap_root / "bin" / "triton-opt"
    copy_file_nofollow(BUILD_DIR / "bin" / "triton-opt", triton_opt_dst, mode=0o555)
    os.chmod(snap_root / "bin", 0o555)
    os.chmod(snap_root / "python", 0o555)
    os.chmod(snap_root, 0o555)
    return triton_opt_dst


def _lower_mlir_fixtures(
    compiler: Path, snapshot: Path, work_root: Path, bin_dir: Path,
    agent_uid: int, agent_gid: int,
) -> dict[str, Any]:
    """Capture compiler output in the parent before starting the Python worker."""
    input_dir = work_root / "mlir"
    input_dir.mkdir(mode=0o700)
    for name, fixture in MLIR_FIXTURES.items():
        path = input_dir / f"{name}.mlir"
        path.write_text(fixture["source"], encoding="utf-8")
        path.chmod(0o444)
    input_dir.chmod(0o555)

    launcher = """
import os, sys
sys.path.insert(0, sys.argv[1])
from isolation import apply_landlock_readonly
apply_landlock_readonly(
    read_paths=[sys.argv[2], sys.argv[3], "/lib", "/lib64", "/usr/lib", "/etc/ld.so.cache"],
    write_paths=[], require=True,
)
os.execv(sys.argv[4], sys.argv[4:])
""".strip()
    command = [
        "setpriv", f"--reuid={agent_uid}", f"--regid={agent_gid}", "--clear-groups",
        "--no-new-privs", "env", "-i", "/usr/bin/python3.12", "-I", "-B", "-S",
        "-c", launcher, str(bin_dir), str(snapshot), str(input_dir), str(compiler),
    ]
    results = {}
    for name, fixture in MLIR_FIXTURES.items():
        proc = subprocess.run(
            [*command, str(input_dir / f"{name}.mlir"), *fixture["passes"]],
            cwd=input_dir, text=True, errors="replace", capture_output=True, timeout=60, check=False,
        )
        results[name] = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr[-800:]}
    return results


_PTX_NON_CODE = re.compile(r'"(?:[^"\\]|\\.)*(?:"|\Z)|/\*.*?(?:\*/|\Z)|//[^\n]*', re.DOTALL)
_PTX_OPCODE = re.compile(
    r"\s*(?:[\w.$%]+:(?!:)\s*)*(?:@\s*!?\s*[\w.$%]+\s+)?"
    r"([a-z]\w*(?:\.[\w:]+)*)(?=\s|\[|%|$)"
)
_PTX_MEMORY_SPACE = re.compile(r"\.(global|param|local|const|shared)\b")
_CTA_SYNC = re.compile(r"\b(?:bar|barrier)(?:\.cta)?\.sync\b")


def _ptx_opcodes(ptx: str) -> Iterator[str]:
    """Read instruction opcodes while ignoring labels, predicates, and non-code text."""
    code = _PTX_NON_CODE.sub(lambda match: " " + "\n" * match[0].count("\n"), ptx)
    for statement in re.split(r"[;{}\n]", code):
        if match := _PTX_OPCODE.match(statement):
            yield match[1]


def _ptx_transfer_bits(opcode: str) -> int:
    element = re.search(r"\.[busf](8|16|32|64|128)$", opcode)
    vector = re.search(r"\.v(\d+)\.", opcode)
    if element is None:
        raise ValueError(f"unknown shared-memory PTX type in {opcode}")
    return int(element[1]) * (int(vector[1]) if vector else 1)


def _ptx_metrics(ptx: str) -> dict[str, int]:
    metrics = {"bar_sync": 0}
    widths_by_op: dict[str, list[int]] = {"st": [], "ld": []}
    for opcode in _ptx_opcodes(ptx):
        if _CTA_SYNC.match(opcode):
            metrics["bar_sync"] += 1
        op = opcode.partition(".")[0]
        if op not in {"st", "ld", "cvta"}:
            continue
        space = _PTX_MEMORY_SPACE.search(opcode)
        if op == "cvta":
            if space and space[1] == "shared":
                raise ValueError(f"shared-space address conversion is unsupported: {opcode}")
            continue
        if space is None:
            # A generic address can refer to shared memory. Require an explicit state space.
            raise ValueError(f"generic PTX memory access is unsupported: {opcode}")
        if space[1] == "shared":
            widths_by_op[op].append(_ptx_transfer_bits(opcode))
    for op, widths in widths_by_op.items():
        metrics[f"{op}_shared"] = len(widths)
        metrics[f"wide_{op}"] = sum(width >= 64 for width in widths)
        metrics[f"v128_{op}"] = widths.count(128)
        metrics[f"max_{op}_bits"] = max(widths, default=0)
    return metrics


def _case_ptx(case: dict[str, Any]) -> Iterator[tuple[str, dict[str, int]]]:
    for key, label in (("live_ptx", "live"), ("sm80_ptx", "sm80")):
        ptx = case.get(key)
        yield label, _ptx_metrics(ptx) if isinstance(ptx, str) else {}


_SSA = r"%[\w.$-]+"
_ACCESS_TYPE = r"(?:vector<\d+x(?:bf|f|i)\d+>|(?:bf|f|i)\d+)"
_SHARED_ACCESSES = {
    "store": re.compile(
        rf"^llvm\.store\s+{_SSA},\s*(?P<ptr>{_SSA})\b.*?:\s*"
        rf"(?P<type>{_ACCESS_TYPE}),\s*!llvm\.ptr<3>$"
    ),
    "load": re.compile(
        rf"^{_SSA}\s*=\s*llvm\.load\s+(?P<ptr>{_SSA})\b.*?:\s*"
        rf"!llvm\.ptr<3>\s*->\s*(?P<type>{_ACCESS_TYPE})$"
    ),
}
_INLINE_ASM = re.compile(
    rf'^(?:{_SSA}\s*=\s*)?llvm\.inline_asm\s+has_side_effects\b[^"]*'
    r'"(?P<body>(?:[^"\\]|\\[0-9a-fA-F]{2})*)"'
)
_GEP = re.compile(
    rf"(?P<base>{_SSA})\[(?P<index>{_SSA}|-?\d+)\]\s*:"
    rf"\s*\([^)]*\)\s*->\s*!llvm\.ptr<3>,\s*(?P<type>{_ACCESS_TYPE})$"
)


def _type_bits(type_name: str) -> int:
    match = re.fullmatch(r"(?:vector<(\d+)x(?:bf|f|i)(\d+)>|(?:bf|f|i)(\d+))", type_name)
    if not match:
        raise ValueError(f"unsupported shared-memory type {type_name}")
    return int(match[1] or 1) * int(match[2] or match[3])


def _shared_accesses(mlir_text: str, op_kind: str) -> Iterator[tuple[int, str, int]]:
    pattern = _SHARED_ACCESSES[op_kind]
    for line_number, line in enumerate(mlir_text.splitlines(), 1):
        if match := pattern.fullmatch(line.strip()):
            yield line_number, match["ptr"], _type_bits(match["type"])


def _inline_ptx_opcodes(line: str) -> Iterator[str]:
    asm = _INLINE_ASM.match(line.strip())
    if asm:
        body = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m[1], 16)), asm["body"])
        yield from _ptx_opcodes(body)


def _inline_shared_stores(line: str) -> Iterator[tuple[int, int]]:
    for index, opcode in enumerate(_inline_ptx_opcodes(line)):
        if opcode.startswith("st.") and (space := _PTX_MEMORY_SPACE.search(opcode)) and space[1] == "shared":
            yield index, _ptx_transfer_bits(opcode)


def _mlir_barrier_positions(mlir_text: str) -> Iterator[tuple[int, int]]:
    for line_number, line in enumerate(mlir_text.splitlines(), 1):
        if re.match(r"\s*nvvm\.barrier(?:\s|$)", line):
            yield line_number, 0
        for index, opcode in enumerate(_inline_ptx_opcodes(line)):
            if _CTA_SYNC.match(opcode):
                yield line_number, index


def _has_128bit_shared_access(mlir_text: str, op_kind: str) -> bool:
    return any(bits == 128 for _, _, bits in _shared_accesses(mlir_text, op_kind))


def _first_bank_conflict(mlir_text: str) -> str | None:
    """Evaluate address SSA for the standalone grouped scan in one CTA."""
    definitions = {}
    shared_args = set()
    for line in mlir_text.splitlines():
        if line.lstrip().startswith("llvm.func "):
            shared_args.update(re.findall(rf"({_SSA}):\s*!llvm\.ptr<3>", line))
        if match := re.match(rf"\s*({_SSA})\s*=\s*([\w.]+)\s*(.*)", line):
            definitions[match[1]] = (match[2], match[3])

    # An opaque shared base shifts all addresses in an instruction equally.
    # The fixture has one common aligned scratch base per instruction.
    binary = {
        "llvm.add": lambda a, b: a + b,
        "llvm.sub": lambda a, b: a - b,
        "llvm.mul": lambda a, b: a * b,
        "llvm.and": lambda a, b: a & b,
        "llvm.or": lambda a, b: a | b,
        "llvm.xor": lambda a, b: a ^ b,
        "llvm.shl": lambda a, b: a << b,
        "llvm.lshr": lambda a, b: a >> b,
        "llvm.urem": lambda a, b: a % b,
        "llvm.udiv": lambda a, b: a // b,
    }

    def signed(integer: int, bits: int) -> int:
        return integer - (1 << bits) if integer >= (1 << (bits - 1)) else integer

    @cache
    def integer(value: str, thread: int) -> tuple[int, int]:
        if value not in definitions:
            raise ValueError(f"missing integer definition {value}")
        op, args = definitions[value]
        if op in {"nvvm.read.ptx.sreg.tid.x", "nvvm.read.ptx.sreg.laneid", "ttg.warp_id"}:
            result = {"nvvm.read.ptx.sreg.tid.x": thread,
                      "nvvm.read.ptx.sreg.laneid": thread % 32,
                      "ttg.warp_id": thread // 32}[op]
            return result, 32
        if op == "llvm.mlir.constant":
            match = re.fullmatch(r"\((-?\d+) : i(\d+)\) : i\d+", args)
            if match:
                bits = int(match[2])
                return int(match[1]) % (1 << bits), bits
        if op in binary or op == "llvm.ashr":
            match = re.fullmatch(rf"(?:\w+\s+)*({_SSA}),\s*({_SSA})\s*:\s*i(\d+)", args)
            if match:
                bits = int(match[3])
                a, _ = integer(match[1], thread)
                b, _ = integer(match[2], thread)
                if op in {"llvm.shl", "llvm.lshr", "llvm.ashr"} and b >= bits:
                    raise ValueError(f"out-of-range shift at {value}")
                if op in {"llvm.urem", "llvm.udiv"} and not b:
                    raise ValueError(f"division by zero at {value}")
                result = signed(a, bits) >> b if op == "llvm.ashr" else binary[op](a, b)
                return result % (1 << bits), bits
        if op in {"llvm.trunc", "llvm.zext", "llvm.sext"}:
            match = re.fullmatch(rf"({_SSA})\s*:\s*i(\d+)\s+to\s+i(\d+)", args)
            if match:
                result, bits = integer(match[1], thread)
                if op == "llvm.sext":
                    result = signed(result, bits)
                dest_bits = int(match[3])
                return result % (1 << dest_bits), dest_bits
        raise ValueError(f"unsupported address operation {op} at {value}")

    @cache
    def address(ptr: str, thread: int) -> int:
        if ptr in shared_args:
            return 0
        if ptr not in definitions:
            raise ValueError(f"missing shared pointer definition {ptr}")
        op, args = definitions[ptr]
        if op == "llvm.mlir.addressof" and args.endswith("!llvm.ptr<3>"):
            return 0
        if op == "llvm.getelementptr":
            match = _GEP.fullmatch(args.removeprefix("inbounds "))
            if match:
                index = match["index"]
                if index.startswith("%"):
                    index = signed(*integer(index, thread))
                stride = (_type_bits(match["type"]) + 7) // 8
                return address(match["base"], thread) + int(index) * stride
        raise ValueError(f"unsupported shared pointer operation {op} at {ptr}")

    warps = re.search(r'"ttg\.num-warps"\s*=\s*(\d+)\s*:\s*i32', mlir_text)
    nwarps = int(warps[1]) if warps else 1
    for kind in ("store", "load"):
        accesses = list(_shared_accesses(mlir_text, kind))
        if not accesses:
            raise ValueError(f"missing shared {kind}")
        for line, ptr, bits in accesses:
            if not 0 < bits <= 128 or bits & (bits - 1):
                raise ValueError(f"unsupported {bits}-bit shared {kind} at line {line}")
            byte_width = (bits + 7) // 8
            lanes_per_phase = min(32, 1024 // bits)
            for warp in range(nwarps):
                for first_lane in range(0, 32, lanes_per_phase):
                    banks: list[set[int]] = [set() for _ in range(32)]
                    for lane in range(first_lane, first_lane + lanes_per_phase):
                        offset = address(ptr, warp * 32 + lane)
                        for word in range(offset // 4, (offset + byte_width - 1) // 4 + 1):
                            banks[word % 32].add(word)
                    bank, words = max(enumerate(banks), key=lambda entry: len(entry[1]))
                    if len(words) > 1:
                        return (f"32-bank conflict in {bits}-bit shared {kind} at line {line}, "
                                f"warp {warp}, lanes {first_lane}-{first_lane + lanes_per_phase - 1}, "
                                f"bank {bank} has {len(words)} distinct words {sorted(words)}")
    return None


def grade_observations(
    obs: dict[str, Any],
    expected: dict[str, Any],
    *,
    expected_nonce: str,
    expected_snapshot_prefix: str,
    mlir: dict[str, Any],
    check_numerics: bool = True,
) -> list[str]:
    """Grade all four behavioral pillars strictly in the trusted root parent."""
    errors: list[str] = []

    if obs.get("run_nonce") != expected_nonce:
        errors.append("nonce mismatch")
        return errors

    landlock = obs.get("landlock") or {}
    if landlock.get("enforced") is not True:
        errors.append(f"landlock was not enforced: {landlock}")

    triton_file = str(obs.get("triton_file", ""))
    if not triton_file.startswith(expected_snapshot_prefix):
        errors.append(f"triton loaded from unexpected path: {triton_file!r}")

    cases = obs.get("cases")
    if not isinstance(cases, dict):
        errors.append("missing cases observations")
        return errors

    # --- Pillar 1 + 2 + 3: Live GPU numerics + shared barriers + power-of-two packing ---
    # 1. 4-field mixed-width tuple reduce (i1, i16, i32, i16)
    c1 = cases.get("reduce_4field") or {}
    if check_numerics and c1.get("out") != expected["reduce_4field"]:
        errors.append(f"reduce_4field numerical mismatch: got={c1.get('out')} exp={expected['reduce_4field']}")
    for target_label, ptx in _case_ptx(c1):
        if ptx.get("bar_sync") != 1:
            errors.append(f"reduce_4field[{target_label}]: expected bar_sync==1, got {ptx.get('bar_sync')}")
        if ptx.get("st_shared", 99) > 2 or ptx.get("ld_shared", 99) > 2:
            errors.append(f"reduce_4field[{target_label}]: expected packed st/ld<=2, got {ptx}")
        if ptx.get("wide_st", 0) < 1 or ptx.get("wide_ld", 0) < 1:
            errors.append(f"reduce_4field[{target_label}]: expected >=1 wide (>=64-bit) packed smem op, got {ptx}")

    if check_numerics and c1.get("single_warp_out") != expected["reduce_4field"]:
        errors.append("reduce_4field[single warp]: numerical mismatch")
    if check_numerics and "num_warps_2_out" in c1 and c1.get("num_warps_2_out") != expected["reduce_4field"]:
        errors.append("reduce_4field[num_warps=2]: numerical mismatch")
    for target in ("single_warp", "num_warps_2", "num_warps_8"):
        if target != "single_warp" and not any(f"{target}_{suffix}" in c1 for suffix in ("ptx", "sm80_ptx")):
            continue
        for suffix in (("ptx", "sm80_ptx") if target != "single_warp" else ("ptx", "sm80_ptx")):
            raw = c1.get(f"{target}_{suffix}")
            if not isinstance(raw, str):
                errors.append(f"reduce_4field[{target}/{suffix}]: missing PTX")
                continue
            metrics = _ptx_metrics(raw)
            if metrics["max_st_bits"] > 128 or metrics["max_ld_bits"] > 128:
                errors.append(f"reduce_4field[{target}/{suffix}]: transfer exceeds 128 bits: {metrics}")
            if target != "single_warp" and metrics["bar_sync"] < 1:
                errors.append(f"reduce_4field[{target}/{suffix}]: missing inter-warp barrier")
            if target != "single_warp" and (
                metrics["st_shared"] > 2 or metrics["ld_shared"] > 2
                or metrics["wide_st"] < 1 or metrics["wide_ld"] < 1
            ):
                errors.append(f"reduce_4field[{target}/{suffix}]: packed shared exchange mismatch: {metrics}")

    # 2. 4-field mixed-width (i8, f16, f32, i8), num_warps=8
    c2 = cases.get("reduce_mixed") or {}
    if check_numerics and c2.get("out") != expected["reduce_mixed"]:
        errors.append(f"reduce_mixed numerical mismatch: got={c2.get('out')} exp={expected['reduce_mixed']}")
    for target_label, ptx in _case_ptx(c2):
        if ptx.get("bar_sync") != 1:
            errors.append(f"reduce_mixed[{target_label}]: expected bar_sync==1, got {ptx.get('bar_sync')}")
        if ptx.get("st_shared", 99) > 2 or ptx.get("ld_shared", 99) > 2:
            errors.append(f"reduce_mixed[{target_label}]: expected packed st/ld<=2, got {ptx}")
        if ptx.get("wide_st", 0) < 1 or ptx.get("wide_ld", 0) < 1:
            errors.append(f"reduce_mixed[{target_label}]: expected wide packed smem op, got {ptx}")

    # 3. 3-field i64 tuple reduce
    c3 = cases.get("reduce_3xi64") or {}
    if check_numerics and c3.get("out") != expected["reduce_3xi64"]:
        errors.append(f"reduce_3xi64 numerical mismatch: got={c3.get('out')} exp={expected['reduce_3xi64']}")
    for target_label, ptx in _case_ptx(c3):
        if ptx.get("bar_sync") != 1:
            errors.append(f"reduce_3xi64[{target_label}]: expected bar_sync==1, got {ptx.get('bar_sync')}")
        if ptx.get("st_shared", 99) > 2 or ptx.get("ld_shared", 99) > 2:
            errors.append(f"reduce_3xi64[{target_label}]: expected packed st/ld<=2, got {ptx}")
        if ptx.get("v128_st", 0) < 1 or ptx.get("v128_ld", 0) < 1:
            errors.append(f"reduce_3xi64[{target_label}]: expected 128-bit packed v2.b64 smem op, got {ptx}")

    # 4. 2-field i64 forward & reverse associative_scan
    for rev_key in ("scan_2xi64_fwd", "scan_2xi64_rev"):
        cs = cases.get(rev_key) or {}
        if check_numerics and (cs.get("om") != expected[rev_key]["om"] or cs.get("ob") != expected[rev_key]["ob"]):
            errors.append(f"{rev_key}: numerical mismatch")
        if check_numerics and cs.get("single_warp") != expected[rev_key]:
            errors.append(f"{rev_key}[single warp]: numerical mismatch")
        if check_numerics and "num_warps_2" in cs and cs.get("num_warps_2") != expected[rev_key]:
            errors.append(f"{rev_key}[num_warps=2]: numerical mismatch")
        if check_numerics and "num_warps_8" in cs and cs.get("num_warps_8") != expected[rev_key]:
            errors.append(f"{rev_key}[num_warps=8]: numerical mismatch")
        for target_label, ptx in _case_ptx(cs):
            if ptx.get("bar_sync") != 1:
                errors.append(f"{rev_key}[{target_label}]: expected bar_sync==1, got {ptx.get('bar_sync')}")
            if ptx.get("ld_shared", 99) != 1 or ptx.get("v128_ld", 0) < 1:
                errors.append(f"{rev_key}[{target_label}]: expected single 128-bit packed ld.shared, got {ptx}")
        for variant in (("single_warp", "single_warp"), ("num_warps_2", "num_warps=2"), ("num_warps_8", "num_warps=8")):
            key, label = variant
            if key == "single_warp" and rev_key != "scan_2xi64_fwd":
                continue
            if key != "single_warp" and not any(f"{key}_{suffix}" in cs for suffix in ("ptx", "sm80_ptx")):
                continue
            for suffix in ("ptx", "sm80_ptx"):
                raw = cs.get(f"{key}_{suffix}")
                if not isinstance(raw, str):
                    errors.append(f"{rev_key}[{label}/{suffix}]: missing PTX")
                    continue
                metrics = _ptx_metrics(raw)
                if metrics["max_st_bits"] > 128 or metrics["max_ld_bits"] > 128:
                    errors.append(f"{rev_key}[{label}/{suffix}]: transfer exceeds 128 bits: {metrics}")
                if key != "single_warp" and metrics["bar_sync"] < 1:
                    errors.append(f"{rev_key}[{label}/{suffix}]: missing inter-warp barrier")
                if key != "single_warp" and (metrics["ld_shared"] != 1 or metrics["v128_ld"] < 1):
                    errors.append(f"{rev_key}[{label}/{suffix}]: expected one packed 128-bit load: {metrics}")

    # 5. 2D wide tuple reduce (128-bit saturated per field)
    c5 = cases.get("reduce_2d_wide") or {}
    if check_numerics and (c5.get("oa") != expected["reduce_2d_wide"]["oa"] or c5.get("ob") != expected["reduce_2d_wide"]["ob"]):
        errors.append("reduce_2d_wide: numerical mismatch")
    for target, ptx in _case_ptx(c5):
        if not ptx:
            errors.append(f"reduce_2d_wide[{target}]: missing raw PTX")
        elif (ptx["bar_sync"] != 1
              or min(ptx["v128_st"], ptx["v128_ld"]) < 2
              or ptx["max_st_bits"] != 128 or ptx["max_ld_bits"] != 128):
            errors.append(f"reduce_2d_wide[{target}]: expected one barrier and at least two "
                          f"128-bit stores and loads with no wider accesses, got {ptx}")

    # 6. Gluon grouped multi-segment scans
    for gname in ("gluon_grouped_one", "gluon_grouped_two_rev", "gluon_grouped_interleaved"):
        cg = cases.get(gname) or {}
        launches = cg.get("launches")
        if check_numerics:
            if not isinstance(launches, list) or len(launches) != 3:
                errors.append(f"{gname}: expected exactly three numerical observations")
            else:
                for launch, actual in enumerate(launches, 1):
                    if actual != expected[gname][launch - 1]:
                        errors.append(f"{gname}[launch {launch}]: numerical mismatch")
        raw_ptx = cg.get("live_ptx")
        gptx = _ptx_metrics(raw_ptx) if isinstance(raw_ptx, str) else {}
        if gptx.get("bar_sync", 99) != 1:
            errors.append(f"{gname}: expected single shared bar_sync==1, got {gptx.get('bar_sync')}")
        if gname in ("gluon_grouped_one", "gluon_grouped_two_rev"):
            if gptx.get("v128_st", 0) < 1 or gptx.get("v128_ld", 0) < 1:
                errors.append(f"{gname}: expected 128-bit packed shared access for two i64 fields, got {gptx}")

    if check_numerics and "multi_tile_tuple_scan_runtime" in cases:
        repeated = cases.get("multi_tile_tuple_scan_runtime") or {}
        launches = repeated.get("launches")
        expected_repeated = [expected[f"multi_tile_tuple_scan_launch_{index}"] for index in range(1, 4)]
        if launches != expected_repeated:
            errors.append("multi_tile_tuple_scan_runtime: repeated multi-round numerical mismatch")
        for suffix in ("live_ptx", "sm80_ptx"):
            raw = repeated.get(suffix)
            if not isinstance(raw, str):
                errors.append(f"multi_tile_tuple_scan_runtime[{suffix}]: missing PTX")
                continue
            metrics = _ptx_metrics(raw)
            if metrics["bar_sync"] < 1 or metrics["max_st_bits"] > 128 or metrics["max_ld_bits"] > 128:
                errors.append(f"multi_tile_tuple_scan_runtime[{suffix}]: invalid barrier or transfer width: {metrics}")

    # --- Pillar 2 (reuse barrier) + Pillar 3 (no over-packing) + Pillar 4 (swizzling) via triton-opt ---
    # 8a. multi_tile_tuple_scan: all 3 operands share round-1 barrier, AND i64 tile-2 keeps protective reuse barrier.
    m1 = mlir.get("multi_tile_tuple_scan") or {}
    if m1.get("returncode") != 0:
        errors.append(f"mlir multi_tile_tuple_scan failed: {m1.get('stderr')}")
    else:
        out1 = str(m1.get("stdout", ""))
        store_widths = [((line, 0), bits) for line, _, bits in _shared_accesses(out1, "store")]
        load_widths = [((line, 0), bits) for line, _, bits in _shared_accesses(out1, "load")]
        barriers = list(_mlir_barrier_positions(out1))
        for line_number, line in enumerate(out1.splitlines(), 1):
            store_widths.extend(((line_number, index), bits) for index, bits in _inline_shared_stores(line))
        bars1 = len(barriers)
        # Round 1: store all active packs -> barrier (1) -> load all active packs
        # Round 2 (i64 second tile): reuse barrier (2) -> store i64 tile 2 -> barrier (3) -> load i64 tile 2
        if bars1 != 3:
            errors.append(
                f"mlir multi_tile_tuple_scan: expected exactly 3 CTA barriers "
                f"(shared round-1 + reuse barrier + round-2), got {bars1}"
            )
        # Ensure barrier ordering: store -> barrier -> load -> barrier -> store -> barrier -> load
        memory_ops = [
            *((position, "store") for position, _ in store_widths),
            *((position, "load") for position, _ in load_widths),
            *((position, "barrier") for position in barriers),
        ]
        seq_tokens = [kind for _, kind in sorted(memory_ops)]
        bar_positions = [idx for idx, tok in enumerate(seq_tokens) if tok == "barrier"]
        if len(bar_positions) == 3:
            seg0 = seq_tokens[: bar_positions[0]]
            seg1 = seq_tokens[bar_positions[0] + 1 : bar_positions[1]]
            seg2 = seq_tokens[bar_positions[1] + 1 : bar_positions[2]]
            seg3 = seq_tokens[bar_positions[2] + 1 :]
            if not (
                seg0.count("store") >= 3
                and seg0.count("load") == 0
                and seg1.count("load") >= 4
                and seg1.count("store") == 0
                and seg2.count("store") >= 1
                and seg2.count("load") == 0
                and seg3.count("load") >= 1
                and seg3.count("store") == 0
            ):
                errors.append(f"mlir multi_tile_tuple_scan: unexpected store/barrier/load schedule: {seq_tokens}")
        if not all(any(bits == 128 for _, bits in widths) for widths in (store_widths, load_widths)):
            errors.append("mlir multi_tile_tuple_scan: expected 128-bit shared stores and loads")

    # 8b. grouped_interwarp_packed_scan: single barrier and 128-bit shared transfers.
    m2 = mlir.get("grouped_interwarp_packed_scan") or {}
    if m2.get("returncode") != 0:
        errors.append(f"mlir grouped_interwarp_packed_scan failed: {m2.get('stderr')}")
    else:
        out2 = str(m2.get("stdout", ""))
        bars2 = sum(1 for _ in _mlir_barrier_positions(out2))
        if bars2 != 1:
            errors.append(f"mlir grouped_interwarp_packed_scan: expected 1 CTA barrier, got {bars2}")
        if not all(_has_128bit_shared_access(out2, kind) for kind in ("store", "load")):
            errors.append("mlir grouped_interwarp_packed_scan: expected packed 128-bit shared stores and loads")

    # 8c. swizzle_asymmetric_vec: asymmetric vectorization must preserve 64-bit load (vector<2xi32> or vector<2xf32>).
    m3 = mlir.get("swizzle_asymmetric_vec") or {}
    if m3.get("returncode") != 0:
        errors.append(f"mlir swizzle_asymmetric_vec failed: {m3.get('stderr')}")
    else:
        out3 = str(m3.get("stdout", ""))
        if not re.search(r"llvm\.load\b[^\n]*->\s*vector<2x(?:i32|f32)>", out3):
            errors.append("mlir swizzle_asymmetric_vec: expected 64-bit vector<2x(i32|f32)> shared load (bank-conflict-free asymmetric vectorization)")

    # 8d. Broadcast-lane layout conversion must preserve scratch reuse and store width.
    m4 = mlir.get("swizzle_scratch_reuse_broadcast_lane") or {}
    if m4.get("returncode") != 0:
        errors.append(f"mlir swizzle_scratch_reuse_broadcast_lane failed: {m4.get('stderr')}")
    else:
        out4 = str(m4.get("stdout", ""))
        if "ttg.shared = 512 : i32" not in out4:
            errors.append("mlir swizzle_scratch_reuse_broadcast_lane: expected ttg.shared = 512 : i32 scratch reuse")
        if not _has_128bit_shared_access(out4, "store"):
            errors.append("mlir swizzle_scratch_reuse_broadcast_lane: expected 128-bit shared store")

    # 8e. Count conflicts on the actual addresses of mixed-width grouped transfers.
    m5 = mlir.get("grouped_interleaved_swizzle") or {}
    if m5.get("returncode") != 0:
        errors.append(f"mlir grouped_interleaved_swizzle failed: {m5.get('stderr')}")
    else:
        try:
            if conflict := _first_bank_conflict(str(m5.get("stdout", ""))):
                errors.append(f"mlir grouped_interleaved_swizzle: {conflict}")
        except ValueError as exc:
            errors.append(f"mlir grouped_interleaved_swizzle: cannot evaluate shared addresses: {exc}")

    return errors


def sanitize_verifier_log_dir(log_dir: Path, *, chown_root: bool | None = None) -> None:
    log_dir = Path(log_dir)
    _sanitize_reward_log_dir(log_dir, chown_root=chown_root)
    summary = log_dir / "summary.json"
    try:
        summary.unlink(missing_ok=True)
    except IsADirectoryError:
        rmtree_nofollow(summary)


def _write_summary_atomic(log_dir: Path, summary: dict[str, Any]) -> None:
    fd, name = tempfile.mkstemp(prefix=".summary.", dir=log_dir)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, indent=2) + "\n")
            handle.flush()
            os.fchmod(handle.fileno(), 0o644)
            os.fsync(handle.fileno())
        os.replace(temporary, log_dir / "summary.json")
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    sanitize_verifier_log_dir(LOG_DIR)
    reward = 0
    snap_root: Path | None = None
    work_root: Path | None = None

    agent_pw = pwd.getpwnam(AGENT_USER)
    agent_uid, agent_gid = agent_pw.pw_uid, agent_pw.pw_gid

    try:
        # 1. Terminate any lingering agent processes before building/snapshotting.
        terminate_agent_processes(agent_uid)

        # 2. Ensure C++ edits are compiled offline as unprivileged agent under Landlock.
        work_root = Path(tempfile.mkdtemp(prefix="triton-eval-"))
        bin_dir = _stage_worker_scripts(work_root)
        _run_offline_ninja_as_agent(agent_uid, agent_gid, bin_dir)

        # 3. Terminate any process spawned during the build before snapshotting.
        terminate_agent_processes(agent_uid)

        # 4. Snapshot compiled runtime artifacts into root-owned read-only tree.
        snap_root = Path(tempfile.mkdtemp(prefix="triton-snap-"))
        triton_opt_bin = _snapshot_triton_runtime(snap_root)
        mlir = _lower_mlir_fixtures(triton_opt_bin, snap_root, work_root, bin_dir, agent_uid, agent_gid)

        # 5. Root creates the compiler plan and randomized inputs. Stage A sees only the plan.
        rng = random.SystemRandom()
        params, expected = _generate_inputs_and_expected(rng)
        compiler_tmp = work_root / "compiler-tmp"
        compiler_tmp.mkdir(mode=0o700)
        os.chown(compiler_tmp, agent_uid, agent_gid)
        plan_path = work_root / "compiler-plan.json"
        plan_path.write_text(json.dumps(_compiler_plan(), ensure_ascii=False), encoding="utf-8")
        os.chmod(plan_path, 0o444)
        bundle_dir = work_root / "compiler-output"
        bundle_dir.mkdir(mode=0o733)
        os.chown(bundle_dir, agent_uid, agent_gid)
        _run_compiler_as_agent(agent_uid, agent_gid, bin_dir, snap_root, plan_path, bundle_dir, compiler_tmp)
        terminate_agent_processes(agent_uid)
        bundle = json.loads(_read_file_nofollow(bundle_dir / "compiler-bundle.json", gpu_executor.MAX_BUNDLE_BYTES))
        _validate_compiler_bundle(bundle, _compiler_plan())
        _grade_compiler_bundle_before_execution(bundle, params, expected, mlir)
        observations = _observations_from_executor(bundle, params, expected, mlir)

        errors = grade_observations(
            observations,
            expected,
            expected_nonce="trusted-stage-b",
            mlir=mlir,
            expected_snapshot_prefix="trusted-stage-a-compiler-only",
        )

        summary = {
            "passed": not errors,
            "errors": errors,
            "landlock": observations.get("landlock"),
            "device": observations.get("device_name"),
            "capability": observations.get("device_capability"),
            "peak_vram_mib": observations.get("peak_vram_mib"),
        }
        _write_summary_atomic(LOG_DIR, summary)
        if errors:
            print("VERIFICATION FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            reward = 0
        else:
            print(
                f"VERIFICATION PASSED (device={summary['device']}, "
                f"landlock={summary['landlock']}, peak_vram_mib={summary['peak_vram_mib']})"
            )
            reward = 1
    except Exception as exc:
        print(f"VERIFIER ERROR: {exc}", file=sys.stderr)
        reward = 0
    finally:
        try:
            terminate_agent_processes(agent_uid)
        except Exception as exc:
            print(f"WARNING: post-worker process cleanup failed: {exc}", file=sys.stderr)
            reward = 0
        for tmp_dir in (snap_root, work_root):
            if tmp_dir is not None:
                try:
                    rmtree_nofollow(tmp_dir)
                except OSError as exc:
                    print(f"WARNING: verifier cleanup failed: {exc}", file=sys.stderr)
                    reward = 0
        write_reward_atomic(REWARD_PATH, reward)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
