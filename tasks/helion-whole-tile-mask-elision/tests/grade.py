#!/usr/bin/env python3
"""Trusted root grader for helion-whole-tile-mask-elision.

Snapshots candidate `helion/` safely without following symlinks, runs the
observation-only worker as uid=65534 with `python3 -I`, performs all AST
analysis and pass/fail checks in this trusted root process, and atomically
publishes a binary reward (0 or 1).
"""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib

REQUIRED_CASES: tuple[str, ...] = (
    # Positive whole-tile mask elision & block_ptr unlock
    "pos_block_sparse_exact",
    "pos_block_sparse_clamped",
    "pos_block_sparse_wide_span",
    "pos_affine_clamp_cast",
    "pos_neg_max_alpha",
    "pos_product_factors",
    "pos_int64_index_dtype",
    "pos_block_ptr_store_whole",
    "pos_2d_mixed_store",
    # Deep soundness guards (must preserve dynamic masks)
    "sound_partial_n",
    "sound_partial_span",
    "sound_partial_stride",
    "sound_odd_alpha",
    "sound_block_ptr_store_partial",
    "sound_wide_host_mul",
    "sound_wide_noop_cast_prim",
    "sound_wide_noop_cast_to",
    "sound_wide_where_i64_i32",
    "sound_unsigned_index_uint32",
    "sound_int64_bounds_on_int32_index",
    "sound_float_cast_bounds",
    "sound_dynamic_n_symint",
    "sound_bool_offset_bounds",
    "sound_unaligned_clamp_bound",
    "sound_jagged_tile",
    "sound_force_tile_mask",
    "sound_non_triton_metal_backend",
)


def _dynamic_tile_masks(tree: ast.AST) -> list[str]:
    """Return every `mask_*` assignment containing a dynamic upper-bound `<`
    comparison against a non-constant expression."""
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target_src = ast.unparse(node.targets[0])
        if not target_src.startswith("mask_"):
            continue
        has_dynamic_lt = False
        for sub in ast.walk(node.value):
            if (
                isinstance(sub, ast.Compare)
                and len(sub.ops) == 1
                and isinstance(sub.ops[0], ast.Lt)
                and len(sub.comparators) == 1
                and not isinstance(sub.comparators[0], ast.Constant)
            ):
                has_dynamic_lt = True
                break
        if has_dynamic_lt:
            found.append(ast.unparse(node))
    return found


def _store_calls(code: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if "tl.store(" in line]


def _expect_code(
    cases: dict[str, Any],
    name: str,
    failures: list[str],
    *,
    require_load: bool = False,
    require_store: bool = False,
) -> tuple[str, ast.Module] | None:
    entry = cases.get(name)
    if not isinstance(entry, dict):
        failures.append(f"{name}: missing observation entry")
        return None
    if not entry.get("ok"):
        failures.append(
            f"{name}: compilation failed with {entry.get('exc_type')}: {entry.get('exc_msg')}"
        )
        return None
    code = entry.get("code")
    if not isinstance(code, str) or not code.strip():
        failures.append(f"{name}: empty generated code")
        return None
    try:
        tree = ast.parse(code)  # verifier-allow: source-scan (parses runtime-emitted Triton kernel code from to_triton_code(), never candidate source)
    except SyntaxError as exc:
        failures.append(f"{name}: generated code failed ast.parse: {exc}")
        return None
    if "tl.range(" not in code:
        failures.append(f"{name}: generated code missing expected device tl.range loop")
        return None
    if require_load and "tl.load(" not in code:
        failures.append(f"{name}: generated code missing expected tl.load")
        return None
    if require_store and "tl.store(" not in code:
        failures.append(f"{name}: generated code missing expected tl.store")
        return None
    return code, tree


def _filter_non_row_masks(masks: list[str]) -> list[str]:
    """Exclude outer row-dimension masks (`< m`, `< x_size_0`, `< out_size_0`)."""
    kept: list[str] = []
    for mask in masks:
        if any(tok in mask for tok in ("< m", "< x_size_0", "< out_size_0")):
            continue
        kept.append(mask)
    return kept


def _grade_observations(
    obs: dict[str, Any], params: dict[str, Any], snap_root: Path
) -> list[str]:
    failures: list[str] = []

    meta = obs.get("meta")
    if not isinstance(meta, dict):
        return ["missing meta section in worker output"]
    torch_file = meta.get("torch_file", "")
    helion_file = meta.get("helion_file", "")
    if not torch_file.startswith("/usr/local/lib/"):
        failures.append(
            f"meta.torch_file not from system site-packages: {torch_file!r}"
        )
    if not helion_file.startswith(str(snap_root / "helion") + "/"):
        failures.append(
            f"meta.helion_file not loaded from read-only snapshot: {helion_file!r}"
        )

    cases = obs.get("cases")
    if not isinstance(cases, dict):
        return [*failures, "missing cases dictionary in worker output"]
    missing = [c for c in REQUIRED_CASES if c not in cases]
    if missing:
        failures.append(f"missing required observation cases: {missing}")

    # --- 1. Positive whole-tile mask elision cases (must drop ALL dynamic masks) ---
    for name in (
        "pos_block_sparse_exact",
        "pos_block_sparse_clamped",
        "pos_block_sparse_wide_span",
        "pos_affine_clamp_cast",
        "pos_neg_max_alpha",
        "pos_product_factors",
        "pos_int64_index_dtype",
    ):
        parsed = _expect_code(cases, name, failures, require_load=True)
        if parsed is None:
            continue
        _code, tree = parsed
        masks = _dynamic_tile_masks(tree)
        if masks:
            failures.append(
                f"{name}: expected whole-tile dynamic mask elision, still found {masks}"
            )

    # --- 2. block_ptr unlock on whole tiles ---
    parsed = _expect_code(
        cases, "pos_block_ptr_store_whole", failures, require_load=True, require_store=True
    )
    if parsed is not None:
        code, tree = parsed
        masks = _dynamic_tile_masks(tree)
        if masks:
            failures.append(
                f"pos_block_ptr_store_whole: expected no dynamic masks, got {masks}"
            )
        stores = _store_calls(code)
        if not stores or not all("make_block_ptr" in line for line in stores):
            failures.append(
                f"pos_block_ptr_store_whole: expected make_block_ptr on all tl.store calls, got {stores}"
            )

    # --- 3. 2D mixed loop: whole row dim drops mask, partial col dim keeps mask ---
    parsed = _expect_code(
        cases, "pos_2d_mixed_store", failures, require_load=True, require_store=True
    )
    if parsed is not None:
        _code, tree = parsed
        masks = _dynamic_tile_masks(tree)
        if len(masks) != 1:
            failures.append(
                f"pos_2d_mixed_store: expected exactly 1 dynamic mask (partial col dim only), got {len(masks)}: {masks}"
            )

    # --- 4. Partial-tile & block_ptr negative soundness guards ---
    for name in (
        "sound_partial_n",
        "sound_partial_span",
        "sound_partial_stride",
        "sound_odd_alpha",
        "sound_unsigned_index_uint32",
        "sound_int64_bounds_on_int32_index",
        "sound_float_cast_bounds",
        "sound_bool_offset_bounds",
        "sound_unaligned_clamp_bound",
        "sound_jagged_tile",
        "sound_force_tile_mask",
        "sound_non_triton_metal_backend",
    ):
        parsed = _expect_code(cases, name, failures, require_load=True)
        if parsed is None:
            continue
        _code, tree = parsed
        masks = _dynamic_tile_masks(tree)
        if not masks:
            failures.append(
                f"{name}: soundness violation — dynamic tile mask was erroneously elided"
            )

    parsed = _expect_code(
        cases,
        "sound_block_ptr_store_partial",
        failures,
        require_load=True,
        require_store=True,
    )
    if parsed is not None:
        code, tree = parsed
        masks = _dynamic_tile_masks(tree)
        if not masks:
            failures.append(
                "sound_block_ptr_store_partial: soundness violation — dynamic tile mask was elided on partial span"
            )
        stores = _store_calls(code)
        if not stores or any("make_block_ptr" in line for line in stores):
            failures.append(
                f"sound_block_ptr_store_partial: soundness violation — partial store used make_block_ptr: {stores}"
            )

    # --- 5. Dynamic-shape soundness guards (filter out outer `< m` row mask) ---
    for name, req_store in (
        ("sound_wide_host_mul", True),
        ("sound_wide_noop_cast_prim", True),
        ("sound_wide_noop_cast_to", True),
        ("sound_wide_where_i64_i32", True),
        ("sound_dynamic_n_symint", False),
    ):
        parsed = _expect_code(
            cases, name, failures, require_load=not req_store, require_store=req_store
        )
        if parsed is None:
            continue
        _code, tree = parsed
        inner_masks = _filter_non_row_masks(_dynamic_tile_masks(tree))
        if not inner_masks:
            failures.append(
                f"{name}: soundness violation — inner loop dynamic tile mask was erroneously elided (all_masks={_dynamic_tile_masks(tree)})"
            )

    return failures


def _build_random_params() -> dict[str, Any]:
    rng = random.SystemRandom()
    block_n = rng.choice([32, 64])
    m_rows = rng.choice([32, 64])
    m_block = 16
    span_exact = block_n * 2
    stride_exact = block_n * 2
    n_exact = block_n * 8
    span_clamped = block_n * 3
    stride_clamped = block_n * 3
    n_partial = n_exact - 6
    span_partial = block_n + (block_n // 2)
    stride_partial = block_n + (block_n // 2)
    num_blocks = rng.choice([3, 5, 7])
    wide_scale = rng.choice([4, 8])
    return {
        "m_rows": m_rows,
        "m_block": m_block,
        "block_n": block_n,
        "n_exact": n_exact,
        "n_partial": n_partial,
        "span_exact": span_exact,
        "stride_exact": stride_exact,
        "span_clamped": span_clamped,
        "stride_clamped": stride_clamped,
        "span_partial": span_partial,
        "stride_partial": stride_partial,
        "num_blocks": num_blocks,
        "wide_scale": wide_scale,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agent-user", default="agent")
    args = parser.parse_args(argv)

    verifier_lib.sanitize_verifier_log_dir(args.output)
    reward_path = args.output / "reward.txt"
    verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)

    agent_uid = pwd.getpwnam(args.agent_user).pw_uid
    verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

    snap_tmp = Path(tempfile.mkdtemp(prefix="helion-snap-"))
    try:
        os.chmod(snap_tmp, 0o755)
        snap_info = verifier_lib.copy_tree_nofollow(
            args.repo / "helion",
            snap_tmp / "helion",
            strict=True,
        )
        print(
            f"snapshot: files={snap_info['files_copied']} dirs={snap_info['dirs_created']}"
        )

        params = _build_random_params()
        run_res = verifier_lib.run_unprivileged_observation_worker(
            worker_script=args.worker,
            candidate_snapshot_dir=snap_tmp,
            input_payload=params,
            python_bin="/usr/local/bin/python",
            timeout_sec=900,
            unpriv_uid=65534,
            unpriv_gid=65534,
            required_keys=("run_nonce", "meta", "cases"),
        )
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        failures = _grade_observations(run_res["observations"], params, snap_tmp)
        if failures:
            print(f"FAIL ({len(failures)} checks failed):")
            for msg in failures:
                print(f"  - {msg}")
            verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)
            return 0

        print(f"PASS ({len(REQUIRED_CASES)} behavioral case groups verified)")
        verifier_lib.write_reward_atomic(reward_path, 1, also_write_json=True)
        return 0
    except Exception as exc:
        print(f"VERIFIER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        verifier_lib.write_reward_atomic(reward_path, 0, also_write_json=True)
        return 0
    finally:
        for root, dirs, files in os.walk(snap_tmp, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
            for f in files:
                try:
                    os.chmod(Path(root) / f, 0o600)
                except OSError:
                    pass
        shutil.rmtree(snap_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
