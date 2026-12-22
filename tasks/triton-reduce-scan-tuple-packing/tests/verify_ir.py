"""Representation-agnostic structural MLIR & SwizzleTest verifier.

Runs triton-opt as unprivileged `agent` with `env -i` on hidden MLIR fixtures,
verifies MLIR round-trip validity, and checks structural lowering invariants
(barrier sharing, packed shared-memory transfers, inter-round scratch-reuse
barriers, bank-conflict-free swizzling, and regression safety) without
over-constraining exact SSA names or element-type spellings.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

FIXTURES_DIR = Path("/tests/fixtures")

TYPE_BITS_RE = re.compile(
    r"^(?:vector<(\d+)x)?(i|f|bf)(\d+)>?$"
)
STORE_RE = re.compile(
    r"\bllvm\.store\b.*:\s*([^,\s]+)\s*,\s*!llvm\.ptr<3>"
)
LOAD_RE = re.compile(
    r"\bllvm\.load\b.*:\s*!llvm\.ptr<3>\s*->\s*([^\s,\)]+)"
)
INLINE_ST_RE = re.compile(
    r"\bllvm\.inline_asm\b.*?\b(?:st\.shared(?:::[a-z]+)?\.(v\d+\.)?b(\d+)|ds_(?:write|store)_b(\d+))"
)
INLINE_LD_RE = re.compile(
    r"\bllvm\.inline_asm\b.*?\b(?:ld\.shared(?:::[a-z]+)?\.(v\d+\.)?b(\d+)|ds_(?:read|load)_b(\d+))"
)
LDMATRIX_RE = re.compile(r"\bnvvm\.ldmatrix\b")
BARRIER_RE = re.compile(r"\b(?:nvvm\.barrier0|nvvm\.barrier|rocdl\.s\.barrier)\b")
FUNC_HEADER_RE = re.compile(r"^\s*llvm\.func\b[^@]*@([A-Za-z0-9_$.]+)\s*\(")
SHARED_ATTR_RE = re.compile(r"ttg\.shared\s*=\s*(\d+)\s*:\s*i32")


@dataclass(frozen=True)
class Event:
    kind: str  # "store" | "load" | "barrier"
    bits: int
    line: str


def _parse_type_bits(ty: str) -> int:
    ty = ty.strip()
    m = TYPE_BITS_RE.match(ty)
    if not m:
        raise AssertionError(f"Unrecognized LLVM shared-memory access type: {ty!r}")
    count = int(m.group(1)) if m.group(1) else 1
    elem_bits = int(m.group(3))
    return count * elem_bits


def _run_triton_opt(triton_opt: Path, args: list[str], mlir_input: str, timeout: int = 120) -> str:
    cmd = [
        "runuser", "-u", "agent", "--",
        "env", "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "HOME=/tmp",
        str(triton_opt),
        *args,
    ]
    proc = subprocess.run(
        cmd,
        input=mlir_input,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"triton-opt failed (rc={proc.returncode}) for args={args}:\n"
            f"STDERR:\n{proc.stderr[-4000:]}"
        )
    return proc.stdout


def _lower_and_verify_roundtrip(triton_opt: Path, fixture_name: str, passes: list[str]) -> str:
    src = (FIXTURES_DIR / fixture_name).read_text(encoding="utf-8")
    lowered = _run_triton_opt(triton_opt, passes, src)
    if not lowered.strip():
        raise AssertionError(f"triton-opt produced empty output for {fixture_name} ({passes})")
    # Round-trip parse & verify lowered IR with triton-opt (no passes).
    _run_triton_opt(triton_opt, [], lowered)
    return lowered


def _extract_functions(mlir_text: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    lines = mlir_text.splitlines()
    i = 0
    while i < len(lines):
        m = FUNC_HEADER_RE.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        body: list[str] = [lines[i]]
        depth = lines[i].count("{") - lines[i].count("}")
        i += 1
        while i < len(lines) and depth > 0:
            body.append(lines[i])
            depth += lines[i].count("{") - lines[i].count("}")
            i += 1
        funcs[name] = body
    return funcs


def _extract_events(func_lines: list[str]) -> list[Event]:
    events: list[Event] = []
    for raw in func_lines:
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if BARRIER_RE.search(line):
            events.append(Event("barrier", 0, line))
            continue
        m = STORE_RE.search(line)
        if m:
            events.append(Event("store", _parse_type_bits(m.group(1)), line))
            continue
        m = LOAD_RE.search(line)
        if m:
            events.append(Event("load", _parse_type_bits(m.group(1)), line))
            continue
        m = INLINE_ST_RE.search(line)
        if m:
            if m.group(3):
                bits = int(m.group(3))
            else:
                vec = int(m.group(1)[1:-1]) if m.group(1) else 1
                bits = vec * int(m.group(2))
            events.append(Event("store", bits, line))
            continue
        m = INLINE_LD_RE.search(line)
        if m:
            if m.group(3):
                bits = int(m.group(3))
            else:
                vec = int(m.group(1)[1:-1]) if m.group(1) else 1
                bits = vec * int(m.group(2))
            events.append(Event("load", bits, line))
            continue
        if LDMATRIX_RE.search(line):
            events.append(Event("load", 128, line))
    return events


def _split_by_barriers(events: list[Event]) -> list[list[Event]]:
    segments: list[list[Event]] = [[]]
    for ev in events:
        if ev.kind == "barrier":
            segments.append([])
        else:
            segments[-1].append(ev)
    return segments


def _require_func(funcs: dict[str, list[str]], name: str) -> list[Event]:
    if name not in funcs:
        raise AssertionError(f"Expected function @{name} in lowered IR; found {sorted(funcs)}")
    return _extract_events(funcs[name])


def check_reduce_tuple(triton_opt: Path) -> None:
    lowered = _lower_and_verify_roundtrip(
        triton_opt,
        "reduce_tuple.mlir",
        ["--allocate-shared-memory", "--convert-triton-gpu-to-llvm", "--canonicalize"],
    )
    funcs = _extract_functions(lowered)

    # 1. @reduce_interwarp_tuple: (i1, i16, i32, i16)
    ev = _require_func(funcs, "reduce_interwarp_tuple")
    segs = _split_by_barriers(ev)
    assert len(segs) == 2, (
        f"@reduce_interwarp_tuple must share 1 barrier (2 segments), got {len(segs) - 1} barriers"
    )
    pre_stores = [e for e in segs[0] if e.kind == "store"]
    pre_loads = [e for e in segs[0] if e.kind == "load"]
    post_stores = [e for e in segs[1] if e.kind == "store"]
    post_loads = [e for e in segs[1] if e.kind == "load"]
    assert not pre_loads, "@reduce_interwarp_tuple must not load shared memory before barrier"
    assert not post_stores, "@reduce_interwarp_tuple must not store shared memory after barrier"
    assert any(e.bits >= 64 for e in pre_stores), (
        f"@reduce_interwarp_tuple must pack compatible fields into >=64-bit store; got {[e.bits for e in pre_stores]}"
    )
    assert any(e.bits >= 64 for e in post_loads), (
        f"@reduce_interwarp_tuple must pack compatible fields into >=64-bit load; got {[e.bits for e in post_loads]}"
    )
    assert sum(e.bits for e in pre_stores) >= 72, (
        f"@reduce_interwarp_tuple stored too few bits: {[e.bits for e in pre_stores]}"
    )
    assert sum(e.bits for e in post_loads) >= 72, (
        f"@reduce_interwarp_tuple loaded too few bits: {[e.bits for e in post_loads]}"
    )

    # 2. @reduce_three_i64: (i64, i64, i64) -> 128-bit pack + 64-bit pack, 1 shared barrier
    ev = _require_func(funcs, "reduce_three_i64")
    segs = _split_by_barriers(ev)
    assert len(segs) == 2, (
        f"@reduce_three_i64 must share 1 barrier, got {len(segs) - 1} barriers"
    )
    pre_stores = [e for e in segs[0] if e.kind == "store"]
    post_loads = [e for e in segs[1] if e.kind == "load"]
    assert not any(e.kind == "load" for e in segs[0]), "@reduce_three_i64 loaded before barrier"
    assert not any(e.kind == "store" for e in segs[1]), "@reduce_three_i64 stored after barrier"
    assert any(e.bits == 128 for e in pre_stores), (
        f"@reduce_three_i64 must emit a 128-bit packed store; got {[e.bits for e in pre_stores]}"
    )
    assert any(e.bits == 128 for e in post_loads), (
        f"@reduce_three_i64 must emit a 128-bit packed load; got {[e.bits for e in post_loads]}"
    )
    assert sum(e.bits for e in pre_stores) >= 192 and sum(e.bits for e in post_loads) >= 192, (
        f"@reduce_three_i64 must transfer all 3x64=192 bits; stores={[e.bits for e in pre_stores]}, loads={[e.bits for e in post_loads]}"
    )

    # 3. @reduce_eight_i16: 8 x i16 -> single 128-bit pack, 1 barrier
    ev = _require_func(funcs, "reduce_eight_i16")
    segs = _split_by_barriers(ev)
    assert len(segs) == 2, (
        f"@reduce_eight_i16 must share 1 barrier, got {len(segs) - 1} barriers"
    )
    pre_stores = [e for e in segs[0] if e.kind == "store"]
    post_loads = [e for e in segs[1] if e.kind == "load"]
    assert not any(e.kind == "load" for e in segs[0]), "@reduce_eight_i16 loaded before barrier"
    assert not any(e.kind == "store" for e in segs[1]), "@reduce_eight_i16 stored after barrier"
    assert any(e.bits == 128 for e in pre_stores), (
        f"@reduce_eight_i16 must pack all 8xi16 into 128-bit store; got {[e.bits for e in pre_stores]}"
    )
    assert any(e.bits == 128 for e in post_loads), (
        f"@reduce_eight_i16 must pack all 8xi16 into 128-bit load; got {[e.bits for e in post_loads]}"
    )

    # 4. @reduce_single_f32 regression check
    ev = _require_func(funcs, "reduce_single_f32")
    segs = _split_by_barriers(ev)
    assert len(segs) == 2, f"@reduce_single_f32 regression: expected 1 barrier, got {len(segs) - 1}"
    assert any(e.kind == "store" for e in segs[0]) and any(e.kind == "load" for e in segs[1])
    print("PASS: reduce_tuple (NVIDIA)")


def check_scan_tuple(triton_opt: Path) -> None:
    targets = [
        (
            "NVIDIA",
            [
                "--allocate-shared-memory",
                "--convert-triton-gpu-to-llvm",
                "--convert-nv-gpu-to-llvm",
                "--canonicalize",
            ],
            32,
        ),
        (
            "AMD-gfx1250",
            [
                "--allocate-amdgpu-shared-memory=arch=gfx1250",
                "--convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250",
                "--canonicalize",
            ],
            64,
        ),
    ]
    for label, passes, expected_packed_bank_load_bits in targets:
        lowered = _lower_and_verify_roundtrip(triton_opt, "scan_tuple.mlir", passes)
        funcs = _extract_functions(lowered)

        # 1. @test_scan_tuple_reverse: (i32, i64, i32) with 4 common reg bits.
        # Round 0 stores all 3 operands -> barrier -> loads all 3 operands ->
        # scratch-reuse barrier -> Round 1 stores i64 -> barrier -> loads i64.
        ev = _require_func(funcs, "test_scan_tuple_reverse")
        segs = _split_by_barriers(ev)
        assert len(segs) == 4, (
            f"[{label}] @test_scan_tuple_reverse must emit exactly 3 barriers "
            f"(round0 + scratch-reuse + round1), got {len(segs) - 1}"
        )
        # Segment 0: round-0 stores for all 3 operands (3 x 128-bit stores), 0 loads
        s0_stores = [e for e in segs[0] if e.kind == "store"]
        s0_loads = [e for e in segs[0] if e.kind == "load"]
        assert not s0_loads, f"[{label}] @test_scan_tuple_reverse loaded before first barrier"
        assert len(s0_stores) >= 3 and all(e.bits == 128 for e in s0_stores), (
            f"[{label}] @test_scan_tuple_reverse round-0 must store all active 128-bit packs; got {[e.bits for e in s0_stores]}"
        )
        # Segment 1: round-0 loads for all 3 operands, 0 stores (proves scratch-reuse barrier exists!)
        s1_stores = [e for e in segs[1] if e.kind == "store"]
        s1_loads = [e for e in segs[1] if e.kind == "load"]
        assert not s1_stores, (
            f"[{label}] @test_scan_tuple_reverse stored before inter-round scratch-reuse barrier (data race!)"
        )
        assert len(s1_loads) >= 6 and all(e.bits == 128 for e in s1_loads), (
            f"[{label}] @test_scan_tuple_reverse round-0 loads mismatch; got {[e.bits for e in s1_loads]}"
        )
        # Segment 2: round-1 i64 store(s), 0 loads
        s2_stores = [e for e in segs[2] if e.kind == "store"]
        s2_loads = [e for e in segs[2] if e.kind == "load"]
        assert not s2_loads, f"[{label}] @test_scan_tuple_reverse loaded in round-1 store phase"
        assert len(s2_stores) >= 1 and all(e.bits == 128 for e in s2_stores), (
            f"[{label}] @test_scan_tuple_reverse round-1 store mismatch; got {[e.bits for e in s2_stores]}"
        )
        # Segment 3: round-1 i64 load(s), 0 stores
        s3_stores = [e for e in segs[3] if e.kind == "store"]
        s3_loads = [e for e in segs[3] if e.kind == "load"]
        assert not s3_stores, f"[{label}] @test_scan_tuple_reverse stored after final barrier"
        assert len(s3_loads) >= 2 and all(e.bits == 128 for e in s3_loads), (
            f"[{label}] @test_scan_tuple_reverse round-1 load mismatch; got {[e.bits for e in s3_loads]}"
        )

        # 2. @test_scan_packed_bank: 2 x i16 -> 1 barrier, >=32-bit store, >=32/64-bit load
        ev = _require_func(funcs, "test_scan_packed_bank")
        segs = _split_by_barriers(ev)
        assert len(segs) == 2, (
            f"[{label}] @test_scan_packed_bank must share 1 barrier, got {len(segs) - 1}"
        )
        pre_stores = [e for e in segs[0] if e.kind == "store"]
        post_loads = [e for e in segs[1] if e.kind == "load"]
        assert not any(e.kind == "load" for e in segs[0])
        assert not any(e.kind == "store" for e in segs[1])
        assert any(e.bits >= 32 for e in pre_stores), (
            f"[{label}] @test_scan_packed_bank must pack 2xi16 into >=32-bit store; got {[e.bits for e in pre_stores]}"
        )
        assert any(e.bits >= expected_packed_bank_load_bits for e in post_loads), (
            f"[{label}] @test_scan_packed_bank must load >= {expected_packed_bank_load_bits}-bit packed; "
            f"got {[e.bits for e in post_loads]}"
        )
        print(f"PASS: scan_tuple ({label})")


def check_scan_interwarp_packed(triton_opt: Path) -> None:
    targets = [
        (
            "NVIDIA",
            ["--allocate-shared-memory", "--convert-triton-gpu-to-llvm", "--canonicalize"],
        ),
        (
            "AMD-gfx1250",
            [
                "--allocate-amdgpu-shared-memory=arch=gfx1250",
                "--convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250",
                "--canonicalize",
            ],
        ),
    ]
    for label, passes in targets:
        lowered = _lower_and_verify_roundtrip(triton_opt, "scan_interwarp_packed.mlir", passes)
        funcs = _extract_functions(lowered)

        # 1. @test_scan_interwarp_packed: (f32, i64, i32) = 128-bit record per total
        ev = _require_func(funcs, "test_scan_interwarp_packed")
        segs = _split_by_barriers(ev)
        assert len(segs) == 2, (
            f"[{label}] @test_scan_interwarp_packed must use 1 barrier, got {len(segs) - 1}"
        )
        pre_stores = [e for e in segs[0] if e.kind == "store"]
        post_loads = [e for e in segs[1] if e.kind == "load"]
        assert not any(e.kind == "load" for e in segs[0])
        assert not any(e.kind == "store" for e in segs[1])
        assert pre_stores and all(e.bits == 128 for e in pre_stores), (
            f"[{label}] @test_scan_interwarp_packed must pack all stores to 128-bit; got {[e.bits for e in pre_stores]}"
        )
        assert len(post_loads) == 128 and all(e.bits == 128 for e in post_loads), (
            f"[{label}] @test_scan_interwarp_packed must emit 128 packed 128-bit loads; "
            f"got count={len(post_loads)}, widths={set(e.bits for e in post_loads)}"
        )

        # 2. @test_scan_interwarp_single_column: (i64, i64) = 128-bit record per total
        ev = _require_func(funcs, "test_scan_interwarp_single_column")
        segs = _split_by_barriers(ev)
        assert len(segs) == 2, (
            f"[{label}] @test_scan_interwarp_single_column must use 1 barrier, got {len(segs) - 1}"
        )
        pre_stores = [e for e in segs[0] if e.kind == "store"]
        post_loads = [e for e in segs[1] if e.kind == "load"]
        assert not any(e.kind == "load" for e in segs[0])
        assert not any(e.kind == "store" for e in segs[1])
        assert pre_stores and all(e.bits == 128 for e in pre_stores), (
            f"[{label}] @test_scan_interwarp_single_column must pack all stores to 128-bit; got {[e.bits for e in pre_stores]}"
        )
        assert len(post_loads) == 64 and all(e.bits == 128 for e in post_loads), (
            f"[{label}] @test_scan_interwarp_single_column must emit 64 packed 128-bit loads; "
            f"got count={len(post_loads)}, widths={set(e.bits for e in post_loads)}"
        )
        print(f"PASS: scan_interwarp_packed ({label})")


def check_convert_broadcast_lane(triton_opt: Path) -> None:
    lowered = _lower_and_verify_roundtrip(
        triton_opt,
        "convert_broadcast_lane.mlir",
        ["--allocate-shared-memory", "--convert-triton-gpu-to-llvm", "--canonicalize"],
    )
    m = SHARED_ATTR_RE.search(lowered)
    assert m is not None, "@convert_ldmatrix_broadcast_lane missing ttg.shared attribute"
    shared_bytes = int(m.group(1))
    assert shared_bytes <= 1024, (
        f"@convert_ldmatrix_broadcast_lane shared memory bloated: expected <= 1024 bytes (512xf16), got {shared_bytes}"
    )
    funcs = _extract_functions(lowered)
    ev = _require_func(funcs, "convert_ldmatrix_broadcast_lane")
    assert any(e.kind == "store" and e.bits == 128 for e in ev), (
        "@convert_ldmatrix_broadcast_lane missing 128-bit shared store"
    )
    ldmatrix_count = sum(1 for line in funcs["convert_ldmatrix_broadcast_lane"] if LDMATRIX_RE.search(line))
    assert ldmatrix_count >= 2, (
        f"@convert_ldmatrix_broadcast_lane expected >=2 nvvm.ldmatrix ops, got {ldmatrix_count}"
    )
    print("PASS: convert_broadcast_lane (NVIDIA)")


def check_swizzle_gtest_log(log_path: Path) -> None:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    required_tests = [
        "SwizzleTest.HiddenGroupedScanRecords",
        "SwizzleTest.HiddenSubwordAccessPreservesLogicalOrder",
        "SwizzleTest.HiddenAsymmetricVectorizationTakesPriorityOverLogicalOrder",
        "SwizzleTest.HiddenRepeatedWarpSwapped32Bank",
        "SwizzleTest.Test128x128Float8Transpose",
    ]
    for name in required_tests:
        if f"[       OK ] {name}" not in text:
            raise AssertionError(f"Missing gtest OK marker for {name}")
    if "[  FAILED  ]" in text:
        raise AssertionError("TestSwizzling reported FAILED tests")
    print(f"PASS: TestSwizzling ({len(required_tests)} required markers verified)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--triton-opt", type=Path, required=True)
    parser.add_argument("--swizzle-log", type=Path, required=True)
    args = parser.parse_args()

    check_swizzle_gtest_log(args.swizzle_log)
    check_reduce_tuple(args.triton_opt)
    check_scan_tuple(args.triton_opt)
    check_scan_interwarp_packed(args.triton_opt)
    check_convert_broadcast_lane(args.triton_opt)
    print("ALL VERIFIER CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
