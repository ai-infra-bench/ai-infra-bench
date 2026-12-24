#!/usr/bin/env python3
"""Trusted root grader for helion-triton-online-softmax-fold.

Snapshots candidate `/workspace/helion` without following symlinks, invokes the
unprivileged observation worker (`nobody`), performs ALL AST structural checks
and IEEE-754 numerical / special-value grading inside this trusted root process
(never importing `helion` or executing untrusted code as root), and atomically
publishes binary 0/1 reward to `reward.txt` and `reward.json`.
"""

from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib


REQUIRED_CASES: tuple[str, ...] = (
    "ce_rolled_even",
    "ce_rolled_masked",
    "ce_persistent_blocked",
    "gate_persistent_unrolled",
    "softmax_fp16",
    "log_softmax_fp32",
    "reject_bf16_ce",
    "reject_bf16_lse",
    "reject_scaled_exp",
    "reject_other_rows",
    "reject_torch_logsumexp",
    "reject_side_effect_between",
    "deep_chain_budget",
    "sem_lse_keepdim_true_fp32",
    "sem_lse_keepdim_false_fp32",
    "sem_lse_keepdim_true_fp64",
    "sem_lse_transformed_fp32",
    "sem_softmax_fp32",
    "sem_cross_entropy_fp32",
)


def _attr_chain(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _attr_chain(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _parse_and_find_triton_kernel(
    code: Any, label: str, failures: list[str]
) -> ast.FunctionDef | None:
    if not isinstance(code, str) or not code.strip():
        failures.append(f"{label}: empty or non-string generated code")
        return None
    try:
        mod = ast.parse(code)
    except SyntaxError as exc:
        failures.append(f"{label}: syntax error in generated code: {exc}")
        return None

    kernels: list[ast.FunctionDef] = []
    for stmt in mod.body:
        if isinstance(stmt, ast.FunctionDef):
            for dec in stmt.decorator_list:
                chain = _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)
                if chain and chain.endswith("jit"):
                    kernels.append(stmt)
                    break
    if len(kernels) != 1:
        failures.append(f"{label}: expected 1 @triton.jit kernel, found {len(kernels)}")
        return None

    fn = kernels[0]
    # Anti-cheating AST audit: kernel body must be pure Triton (no imports, eval, exec, torch calls)
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            failures.append(f"{label}: forbidden import inside @triton.jit kernel")
            return None
        if isinstance(node, ast.Call):
            cname = _attr_chain(node.func)
            if cname in ("eval", "exec", "__import__", "getattr", "setattr", "open"):
                failures.append(f"{label}: forbidden builtin call {cname!r} inside @triton.jit kernel")
                return None
            if cname and cname.startswith("torch."):
                failures.append(f"{label}: forbidden torch.* call {cname!r} inside @triton.jit kernel")
                return None
    return fn


def _is_tl_range_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    cname = _attr_chain(node.func)
    return cname in ("tl.range", "tl.static_range", "range")


def _count_reduction_loops(fn: ast.FunctionDef) -> int:
    """Count `for ... in tl.range(...)` loops that iterate over a reduction dimension.

    Excludes outer persistent grid loops (`for lid_0 in ...` or `for pid in ...`
    whose target starts with `lid` / `pid` or contains another nested `for` loop).
    """
    loops: list[ast.For] = [n for n in ast.walk(fn) if isinstance(n, ast.For) and _is_tl_range_call(n.iter)]
    # A reduction loop is an innermost `tl.range` loop (contains no nested `ast.For`)
    # or explicitly iterates over a reduction offset (not an outer persistent grid loop).
    leaf_loops = [
        lp for lp in loops
        if not any(isinstance(sub, ast.For) and sub is not lp for sub in ast.walk(lp))
    ]
    return len(leaf_loops)


def _count_tl_loads_in_leaf_loops(fn: ast.FunctionDef) -> int:
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and _is_tl_range_call(n.iter)]
    leaf_loops = [
        lp for lp in loops
        if not any(isinstance(sub, ast.For) and sub is not lp for sub in ast.walk(lp))
    ]
    loads = 0
    for lp in leaf_loops:
        for node in ast.walk(lp):
            if isinstance(node, ast.Call) and _attr_chain(node.func) == "tl.load":
                loads += 1
    return loads


def _decode_val(v: Any) -> float:
    if v == "nan":
        return float("nan")
    if v == "inf":
        return float("inf")
    if v == "-inf":
        return float("-inf")
    return float(v)


def _check_semantic_lse(
    name: str,
    entry: dict[str, Any],
    *,
    rtol: float,
    atol: float,
    expect_row_mask_zero: bool,
    failures: list[str],
) -> None:
    fn_f = _parse_and_find_triton_kernel(entry.get("folded"), f"{name}.folded", failures)
    fn_u = _parse_and_find_triton_kernel(entry.get("unfolded"), f"{name}.unfolded", failures)
    if fn_f is None or fn_u is None:
        return

    loops_u = _count_reduction_loops(fn_u)
    loops_f = _count_reduction_loops(fn_f)
    if loops_u != 2:
        failures.append(f"{name}: expected 2 unfolded reduction loops, got {loops_u}")
    if loops_f != 1:
        failures.append(f"{name}: expected 1 folded reduction loop, got {loops_f}")

    loads_u = _count_tl_loads_in_leaf_loops(fn_u)
    loads_f = _count_tl_loads_in_leaf_loops(fn_f)
    if loads_u < 2 or loads_f != 1:
        failures.append(f"{name}: expected single row tl.load in folded loop (unfolded={loads_u}, folded={loads_f})")

    m_f = [_decode_val(v) for v in entry["m_folded"]]
    s_f = [_decode_val(v) for v in entry["s_folded"]]
    m_u = [_decode_val(v) for v in entry["m_unfolded"]]
    s_u = [_decode_val(v) for v in entry["s_unfolded"]]
    n = len(m_u)
    if len(m_f) != n or len(s_f) != n or len(s_u) != n:
        failures.append(f"{name}: output length mismatch")
        return

    # Row-by-row checks matching _build_adversarial_matrix layout:
    # 0..3 & 8..n-1: finite (wide range, negative, ascending, leading -inf chunk, random)
    # 4: all -inf -> m == -inf, s == NaN
    # 5: contains +inf -> m == +inf, s == NaN
    # 6: NaN in first chunk -> s == NaN (even under NaN-dropping tl.maximum)
    # 7: NaN in tail chunk -> s == NaN (even under NaN-dropping tl.maximum)
    for row_idx in range(n):
        if row_idx == 4:
            if m_f[row_idx] != float("-inf"):
                failures.append(f"{name} row 4 (all -inf): expected m=-inf, got {m_f[row_idx]}")
            if not math.isnan(s_f[row_idx]):
                failures.append(f"{name} row 4 (all -inf): expected s=NaN, got {s_f[row_idx]}")
        elif row_idx == 5:
            if m_f[row_idx] != float("inf"):
                failures.append(f"{name} row 5 (+inf): expected m=+inf, got {m_f[row_idx]}")
            if not math.isnan(s_f[row_idx]):
                failures.append(f"{name} row 5 (+inf): expected s=NaN, got {s_f[row_idx]}")
        elif row_idx in (6, 7):
            if not math.isnan(s_f[row_idx]):
                failures.append(f"{name} row {row_idx} (NaN chunk): expected s=NaN, got {s_f[row_idx]}")
        else:
            if not (math.isfinite(m_f[row_idx]) and math.isfinite(s_f[row_idx])):
                failures.append(f"{name} row {row_idx} (finite): non-finite output m={m_f[row_idx]} s={s_f[row_idx]}")
                continue
            if abs(m_f[row_idx] - m_u[row_idx]) > atol + rtol * abs(m_u[row_idx]):
                failures.append(f"{name} row {row_idx}: max mismatch folded={m_f[row_idx]} vs unfolded={m_u[row_idx]}")
            # Allow slightly wider tolerance on row 2 (smooth ascending) for online rescale rounding
            row_rtol = max(rtol, 2e-3) if row_idx == 2 else rtol
            if abs(s_f[row_idx] - s_u[row_idx]) > atol + row_rtol * abs(s_u[row_idx]):
                failures.append(f"{name} row {row_idx}: sum mismatch folded={s_f[row_idx]} vs unfolded={s_u[row_idx]}")

    if expect_row_mask_zero:
        # Check that out-of-bounds masked row lanes stored to s_out carry 0.0 (not NaN or >0)
        s_stores = [rec for rec in entry.get("store_log_folded", []) if rec.get("name") == "s_out" and rec.get("masked_vals")]
        if not s_stores:
            failures.append(f"{name}: expected masked partial-row tile store to s_out")
        else:
            for rec in s_stores:
                for mv in rec["masked_vals"]:
                    v = _decode_val(mv)
                    if math.isnan(v) or v != 0.0:
                        failures.append(f"{name}: fully-masked out-of-bounds row produced s={mv!r}, expected 0.0")


def _grade(obs: dict[str, Any], snap_resolved: str) -> tuple[bool, list[str]]:
    failures: list[str] = []

    # 1. Verify all loaded Helion modules originated from the read-only snapshot.
    sources = obs.get("sources") or {}
    for key in ("helion", "triton_backend", "config", "settings"):
        p = sources.get(key)
        if not isinstance(p, str) or not p.startswith(snap_resolved + "/"):
            failures.append(f"source provenance violation for {key}: {p!r} not under {snap_resolved!r}")

    cases = obs.get("cases") or {}
    for req in REQUIRED_CASES:
        if req not in cases:
            failures.append(f"missing case {req}")
            continue
        if not cases[req].get("ok"):
            failures.append(f"case {req} raised error: {cases[req].get('error')}")

    if failures:
        return False, failures

    def val(name: str) -> dict[str, Any]:
        return cases[name]["value"]

    # 2. Structural folding + gating checks
    ce_even = val("ce_rolled_even")
    fn_f = _parse_and_find_triton_kernel(ce_even["folded"], "ce_rolled_even.folded", failures)
    fn_u = _parse_and_find_triton_kernel(ce_even["unfolded"], "ce_rolled_even.unfolded", failures)
    fn_nfm_f = _parse_and_find_triton_kernel(ce_even["no_fast_math_fused"], "ce_rolled_even.no_fast_math_fused", failures)
    fn_nfm_u = _parse_and_find_triton_kernel(ce_even["no_fast_math_unfused"], "ce_rolled_even.no_fast_math_unfused", failures)
    if fn_f and fn_u:
        if _count_reduction_loops(fn_u) != 2 or _count_reduction_loops(fn_f) != 1:
            failures.append(f"ce_rolled_even: expected 2->1 loops, got {_count_reduction_loops(fn_u)}->{_count_reduction_loops(fn_f)}")
        if _count_tl_loads_in_leaf_loops(fn_f) != 1:
            failures.append(f"ce_rolled_even: expected 1 tl.load in folded loop, got {_count_tl_loads_in_leaf_loops(fn_f)}")
    if fn_nfm_f and fn_nfm_u:
        if _count_reduction_loops(fn_nfm_f) != 2:
            failures.append(f"ce_rolled_even.no_fast_math_fused: expected 2 loops without fast_math, got {_count_reduction_loops(fn_nfm_f)}")
        if ce_even["no_fast_math_fused"] != ce_even["no_fast_math_unfused"]:
            failures.append("ce_rolled_even: reduction_fusion=True changed codegen when fast_math=False")

    for cname in ("ce_rolled_masked", "ce_persistent_blocked"):
        c = val(cname)
        f1 = _parse_and_find_triton_kernel(c["folded"], f"{cname}.folded", failures)
        u1 = _parse_and_find_triton_kernel(c["unfolded"], f"{cname}.unfolded", failures)
        if f1 and u1:
            if _count_reduction_loops(u1) != 2 or _count_reduction_loops(f1) != 1:
                failures.append(f"{cname}: expected 2->1 loops, got {_count_reduction_loops(u1)}->{_count_reduction_loops(f1)}")
            if _count_tl_loads_in_leaf_loops(f1) != 1:
                failures.append(f"{cname}: expected 1 tl.load in folded loop, got {_count_tl_loads_in_leaf_loops(f1)}")

    gp = val("gate_persistent_unrolled")
    if gp["with_fusion"] != gp["without_fusion"]:
        failures.append("gate_persistent_unrolled: persistent reduction changed under reduction_fusion=True")
    fn_gp = _parse_and_find_triton_kernel(gp["with_fusion"], "gate_persistent_unrolled", failures)
    if fn_gp and _count_reduction_loops(fn_gp) != 0:
        failures.append(f"gate_persistent_unrolled: expected 0 loops, got {_count_reduction_loops(fn_gp)}")

    # Softmax / log_softmax have 3 rolled loops unfolded -> 2 rolled loops folded
    for cname in ("softmax_fp16", "log_softmax_fp32"):
        c = val(cname)
        f1 = _parse_and_find_triton_kernel(c["folded"], f"{cname}.folded", failures)
        u1 = _parse_and_find_triton_kernel(c["unfolded"], f"{cname}.unfolded", failures)
        if f1 and u1:
            if _count_reduction_loops(u1) != 3 or _count_reduction_loops(f1) != 2:
                failures.append(f"{cname}: expected 3->2 loops, got {_count_reduction_loops(u1)}->{_count_reduction_loops(f1)}")

    # 3. Soundness rejections (MUST remain 2 loops!)
    for rname in (
        "reject_bf16_ce",
        "reject_bf16_lse",
        "reject_scaled_exp",
        "reject_other_rows",
        "reject_torch_logsumexp",
        "reject_side_effect_between",
    ):
        fn_r = _parse_and_find_triton_kernel(val(rname)["code"], rname, failures)
        if fn_r and _count_reduction_loops(fn_r) != 2:
            failures.append(f"{rname}: unsound fold! expected 2 loops, got {_count_reduction_loops(fn_r)}")

    # Deep chain must compile cleanly without blowing up (either 2 loops if over budget, or valid code)
    _parse_and_find_triton_kernel(val("deep_chain_budget")["code"], "deep_chain_budget", failures)

    # 4. Semantic IEEE-754 + finite accuracy checks
    _check_semantic_lse("sem_lse_keepdim_true_fp32", val("sem_lse_keepdim_true_fp32"), rtol=1e-4, atol=1e-4, expect_row_mask_zero=True, failures=failures)
    _check_semantic_lse("sem_lse_keepdim_false_fp32", val("sem_lse_keepdim_false_fp32"), rtol=1e-4, atol=1e-4, expect_row_mask_zero=True, failures=failures)
    _check_semantic_lse("sem_lse_keepdim_true_fp64", val("sem_lse_keepdim_true_fp64"), rtol=1e-10, atol=1e-10, expect_row_mask_zero=True, failures=failures)
    _check_semantic_lse("sem_lse_transformed_fp32", val("sem_lse_transformed_fp32"), rtol=1e-4, atol=1e-4, expect_row_mask_zero=True, failures=failures)

    sm_sem = val("sem_softmax_fp32")
    fn_sm_f = _parse_and_find_triton_kernel(sm_sem["folded"], "sem_softmax_fp32.folded", failures)
    fn_sm_u = _parse_and_find_triton_kernel(sm_sem["unfolded"], "sem_softmax_fp32.unfolded", failures)
    if fn_sm_f and fn_sm_u:
        if _count_reduction_loops(fn_sm_u) != 3 or _count_reduction_loops(fn_sm_f) != 2:
            failures.append(f"sem_softmax_fp32: expected 3->2 loops, got {_count_reduction_loops(fn_sm_u)}->{_count_reduction_loops(fn_sm_f)}")
    if not math.isfinite(sm_sem["max_abs_diff"]) or sm_sem["max_abs_diff"] > 1e-4:
        failures.append(f"sem_softmax_fp32: max_abs_diff too large: {sm_sem['max_abs_diff']}")
    for i, rs in enumerate(sm_sem["row_sums"]):
        v = _decode_val(rs)
        if not math.isfinite(v) or abs(v - 1.0) > 1e-4:
            failures.append(f"sem_softmax_fp32 row {i}: row sum {v} != 1.0")

    ce_sem = val("sem_cross_entropy_fp32")
    fn_ce_f = _parse_and_find_triton_kernel(ce_sem["folded"], "sem_cross_entropy_fp32.folded", failures)
    fn_ce_u = _parse_and_find_triton_kernel(ce_sem["unfolded"], "sem_cross_entropy_fp32.unfolded", failures)
    if fn_ce_f and fn_ce_u:
        if _count_reduction_loops(fn_ce_u) != 2 or _count_reduction_loops(fn_ce_f) != 1:
            failures.append(f"sem_cross_entropy_fp32: expected 2->1 loops, got {_count_reduction_loops(fn_ce_u)}->{_count_reduction_loops(fn_ce_f)}")
    for i, (vf_s, vu_s) in enumerate(zip(ce_sem["out_folded"], ce_sem["out_unfolded"])):
        vf, vu = _decode_val(vf_s), _decode_val(vu_s)
        if not math.isfinite(vf) or abs(vf - vu) > 1e-4 + 1e-4 * abs(vu):
            failures.append(f"sem_cross_entropy_fp32 row {i}: mismatch folded={vf} vs unfolded={vu}")

    return len(failures) == 0, failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output)
    reward_txt = out_dir / "reward.txt"
    reward = 0

    try:
        verifier_lib.sanitize_verifier_log_dir(out_dir)
        verifier_lib.write_reward_atomic(reward_txt, 0, also_write_json=True)

        payload = {
            "seed": 1000 + secrets.randbelow(8000),
            "rand_even_v": secrets.choice([1024, 2048, 4096]),
            "rand_odd_v": 280 + 2 * secrets.randbelow(40) + 1,
        }

        with tempfile.TemporaryDirectory(dir="/opt") as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            snap_repo = root / "helion_snap"
            verifier_lib.copy_tree_nofollow(Path(args.repo), snap_repo)
            worker_dst = root / "worker.py"
            shutil.copyfile(args.worker, worker_dst)
            worker_dst.chmod(0o444)

            snap_resolved = str(snap_repo.resolve())
            run = verifier_lib.run_unprivileged_observation_worker(
                worker_dst,
                snap_repo,
                payload,
                timeout_sec=300,
                required_keys=("run_nonce", "sources", "cases"),
                extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            )
            obs = run["observations"]

        ok, failures = _grade(obs, snap_resolved)
        if ok:
            reward = 1
            print("[verifier] PASS: all online-softmax structural, soundness, and IEEE-754 semantic checks succeeded")
        else:
            reward = 0
            print(f"[verifier] FAIL ({len(failures)} issues):")
            for f in failures[:30]:
                print(f"  - {f}")
    except Exception as exc:
        reward = 0
        print(f"[verifier] ERROR: {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()
    finally:
        verifier_lib.write_reward_atomic(reward_txt, reward, also_write_json=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
