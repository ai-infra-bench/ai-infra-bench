#!/usr/bin/env python3
"""Trusted root verifier for jax-noop-dce-stablehlo-determinism.

Never imports candidate code or JAX. Terminates leftover agent processes,
snapshots /workspace/jax/jax safely with O_NOFOLLOW into a root-owned read-only
directory, runs observation-only unprivileged worker subprocesses (uid=65534),
computes all reference expectations in pure Python, and publishes atomic 0/1
rewards to /logs/verifier/reward.{txt,json}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import verifier_lib


def _approx_equal(actual: float, expected: float, *, atol: float = 1e-4, rtol: float = 1e-4) -> bool:
    if not (math.isfinite(actual) and math.isfinite(expected)):
        return False
    return abs(actual - expected) <= atol + rtol * abs(expected)


def _matrix_approx_equal(
    actual: list[list[float]],
    expected: list[list[float]],
    *,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    for row_a, row_e in zip(actual, expected):
        if not isinstance(row_a, list) or len(row_a) != len(row_e):
            return False
        for va, ve in zip(row_a, row_e):
            if not _approx_equal(float(va), float(ve), atol=atol, rtol=rtol):
                return False
    return True


def _ref_fori(x_mat: list[list[float]], y_i32: list[int]) -> list[list[float]]:
    n = len(y_i32)
    arr = [0] * n
    acc = 0
    for i in range(n):
        arr[i] = acc
        acc += y_i32[i]

    def bar(x: list[list[float]]) -> tuple[list[list[float]], float]:
        out = [[x[r][c] * float(arr[r]) for c in range(len(x[r]))] for r in range(n)]
        return out, float(acc)

    baz, acc_f = bar(x_mat)
    x2 = [[baz[r][c] + acc_f for c in range(len(baz[r]))] for r in range(n)]
    baz2, _ = bar(x2)
    return [[baz2[r][c] * 5.0 for c in range(len(baz2[r]))] for r in range(n)]


def _ref_cond(x_mat: list[list[float]], y_f32: list[float], flag: bool) -> list[list[float]]:
    if flag:
        a = [math.sin(v) + 1.0 for v in y_f32]
        s = sum(y_f32)
    else:
        a = [math.cos(v) - 1.0 for v in y_f32]
        s = sum(y_f32) * 2.0

    def mid(x: list[list[float]]) -> tuple[list[list[float]], float]:
        out = [[x[r][c] * (a[r] + s) for c in range(len(x[r]))] for r in range(len(x))]
        return out, s * 3.0

    u, s_out = mid(x_mat)
    x2 = [[u[r][c] + s_out for c in range(len(u[r]))] for r in range(len(u))]
    u2, _ = mid(x2)
    return [[u2[r][c] * 2.0 for c in range(len(u2[r]))] for r in range(len(u2))]


def _ref_scan(x_mat: list[list[float]], y_f32: list[float]) -> list[list[float]]:
    carry = 0.0
    ys = []
    for elem in y_f32:
        carry = carry + elem * 0.5
        ys.append(carry * 2.0 + math.sin(elem))

    def mid(x: list[list[float]]) -> tuple[list[list[float]], float]:
        out = [[x[r][c] * (ys[r] + carry) for c in range(len(x[r]))] for r in range(len(x))]
        return out, carry * 4.0

    u, c_out = mid(x_mat)
    x2 = [[u[r][c] + c_out for c in range(len(u[r]))] for r in range(len(u))]
    u2, _ = mid(x2)
    return [[u2[r][c] * 2.0 for c in range(len(u2[r]))] for r in range(len(u2))]


def _ref_prim(x_mat: list[list[float]], y_f32: list[float]) -> list[list[float]]:
    s = [math.sin(v) + math.cos(v) for v in y_f32]
    a = [v * 1.5 for v in s]
    b = sum(v * v for v in s)

    def mid(x: list[list[float]]) -> tuple[list[list[float]], float]:
        out = [[x[r][c] * (a[r] + b) for c in range(len(x[r]))] for r in range(len(x))]
        return out, b - 1.0

    u, b_out = mid(x_mat)
    x2 = [[u[r][c] + b_out for c in range(len(u[r]))] for r in range(len(u))]
    u2, _ = mid(x2)
    return [[u2[r][c] * 0.5 for c in range(len(u2[r]))] for r in range(len(u2))]


def _generate_inputs() -> dict[str, Any]:
    rng = random.SystemRandom()
    x_mat = [[round(rng.uniform(-1.5, 1.5), 3) for _ in range(8)] for _ in range(4)]
    y_i32 = [rng.randint(1, 5) for _ in range(4)]
    y_f32 = [round(rng.uniform(-1.2, 1.2), 3) for _ in range(4)]
    scalar_a = round(rng.uniform(0.35, 1.75), 4)
    scalar_b = round(rng.uniform(-1.45, -0.25), 4)
    return {
        "x_mat": x_mat,
        "y_i32": y_i32,
        "y_f32": y_f32,
        "scalar_a": scalar_a,
        "scalar_b": scalar_b,
    }


def _check_all(
    snap_jax_dir: Path,
    inputs: dict[str, Any],
    fresh_obs: dict[str, Any],
    full_obs: dict[str, Any],
) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    expected_prefix = str(snap_jax_dir.resolve()) + "/"

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # 0. Provenance checks
    for label, obs in (("fresh_worker", fresh_obs), ("full_worker", full_obs)):
        jf = str(obs.get("jax_file", ""))
        jlf = str(obs.get("jaxlib_file", ""))
        plats = obs.get("platforms")
        record(
            f"provenance.{label}.jax_snapshot",
            jf.startswith(expected_prefix),
            f"jax_file={jf!r}, expected_prefix={expected_prefix!r}",
        )
        record(
            f"provenance.{label}.jaxlib_system",
            jlf.startswith("/usr/local/lib/") and "site-packages/jaxlib/" in jlf,
            f"jaxlib_file={jlf!r}",
        )
        record(
            f"provenance.{label}.cpu_platform",
            plats == ["cpu"],
            f"platforms={plats!r}",
        )

    # 1. Trace-history StableHLO determinism & numerical outputs
    fresh_low = fresh_obs.get("fresh_lowerings") or {}
    det = full_obs.get("determinism") or {}
    refs = {
        "fori_loop_jit_step": _ref_fori(inputs["x_mat"], inputs["y_i32"]),
        "cond_jit_branches": {
            "true": _ref_cond(inputs["x_mat"], inputs["y_f32"], True),
            "false": _ref_cond(inputs["x_mat"], inputs["y_f32"], False),
        },
        "scan_jit_step": _ref_scan(inputs["x_mat"], inputs["y_f32"]),
        "nested_jit_prim": _ref_prim(inputs["x_mat"], inputs["y_f32"]),
    }

    for name in ("fori_loop_jit_step", "cond_jit_branches", "scan_jit_step", "nested_jit_prim"):
        f_entry = fresh_low.get(name) or {}
        d_entry = det.get(name) or {}
        wh_text = d_entry.get("with_history_text", "")
        ac_text = d_entry.get("after_clear_text", "")
        fr_text = f_entry.get("text", "")
        valid_hlo = (
            isinstance(wh_text, str)
            and "module @" in wh_text
            and "func.func " in wh_text
            and int(d_entry.get("with_history_n_funcs", 0)) >= 4
        )
        record(
            f"determinism.{name}.valid_stablehlo",
            valid_hlo,
            f"n_funcs_hist={d_entry.get('with_history_n_funcs')} n_funcs_fresh={f_entry.get('n_funcs')}",
        )
        record(
            f"determinism.{name}.history_matches_after_clear",
            valid_hlo and wh_text == ac_text,
            f"hist_funcs={d_entry.get('with_history_n_funcs')} clear_funcs={d_entry.get('after_clear_n_funcs')} "
            f"sha_eq={d_entry.get('with_history_sha256') == d_entry.get('after_clear_sha256')}",
        )
        record(
            f"determinism.{name}.history_matches_fresh_process",
            valid_hlo and wh_text == fr_text,
            f"hist_funcs={d_entry.get('with_history_n_funcs')} fresh_funcs={f_entry.get('n_funcs')} "
            f"sha_eq={d_entry.get('with_history_sha256') == f_entry.get('sha256')}",
        )
        num_out = d_entry.get("numeric_output")
        if name == "cond_jit_branches":
            ok_num = (
                isinstance(num_out, dict)
                and _matrix_approx_equal(num_out.get("true"), refs[name]["true"])
                and _matrix_approx_equal(num_out.get("false"), refs[name]["false"])
            )
        else:
            ok_num = _matrix_approx_equal(num_out, refs[name])
        record(f"determinism.{name}.numeric_correct", ok_num, f"topology={name}")

    # 2. dce_jaxpr identity on no-op vs real DCE pruning
    sem = full_obs.get("dce_semantics") or {}
    a = float(inputs["scalar_a"])
    b = float(inputs["scalar_b"])

    nm = sem.get("noop_multi") or {}
    nm_ev = nm.get("eval_result") or []
    record(
        "dce_semantics.noop_multi",
        nm.get("is_same") is True
        and nm.get("used_inputs") == [True, True]
        and nm.get("n_invars") == 2
        and nm.get("n_outvars") == 2
        and len(nm_ev) == 2
        and _approx_equal(nm_ev[0], math.sin(a) * b)
        and _approx_equal(nm_ev[1], a + b),
        f"obs={nm!r}",
    )

    ni = sem.get("noop_instantiate") or {}
    record(
        "dce_semantics.noop_instantiate",
        ni.get("is_same") is True
        and ni.get("used_inputs") == [True, True]
        and ni.get("n_invars") == 2
        and ni.get("n_outvars") == 1,
        f"obs={ni!r}",
    )

    pi = sem.get("prune_unused_input") or {}
    pi_ev = pi.get("eval_result") or []
    record(
        "dce_semantics.prune_unused_input",
        pi.get("is_same") is False
        and pi.get("used_inputs") == [True, False]
        and pi.get("orig_n_invars") == 2
        and pi.get("n_invars") == 1
        and pi.get("n_outvars") == 1
        and len(pi_ev) == 1
        and _approx_equal(pi_ev[0], math.sin(a) + 1.0),
        f"obs={pi!r}",
    )

    po = sem.get("prune_dead_output") or {}
    po_ev = po.get("eval_result") or []
    record(
        "dce_semantics.prune_dead_output",
        po.get("is_same") is False
        and po.get("used_inputs") == [True, False]
        and po.get("orig_n_invars") == 2
        and po.get("n_invars") == 1
        and po.get("orig_n_outvars") == 2
        and po.get("n_outvars") == 1
        and int(po.get("n_eqns", 99)) < int(po.get("orig_n_eqns", 0))
        and len(po_ev) == 1
        and _approx_equal(po_ev[0], math.sin(a) + 2.0),
        f"obs={po!r}",
    )

    di = sem.get("prune_dead_internal_eqn") or {}
    di_ev = di.get("eval_result") or []
    record(
        "dce_semantics.prune_dead_internal_eqn",
        di.get("is_same") is False
        and di.get("used_inputs") == [True, True]
        and int(di.get("orig_n_eqns", 0)) >= 4
        and di.get("n_eqns") == 1
        and len(di_ev) == 1
        and _approx_equal(di_ev[0], a + b),
        f"obs={di!r}",
    )

    pn = sem.get("prune_nested_pjit_dead_output") or {}
    pn_ev = pn.get("eval_result") or []
    record(
        "dce_semantics.prune_nested_pjit_dead_output",
        pn.get("is_same") is False
        and pn.get("used_inputs") == [True, True]
        and pn.get("orig_n_eqns") == 1
        and pn.get("n_eqns") == 1
        and pn.get("orig_eqn_n_outvars") == 2
        and pn.get("dced_eqn_n_outvars") == 1
        and pn.get("orig_inner_n_outvars") == 2
        and pn.get("dced_inner_n_outvars") == 1
        and int(pn.get("dced_inner_n_eqns", 99)) < int(pn.get("orig_inner_n_eqns", 0))
        and len(pn_ev) == 1
        and _approx_equal(pn_ev[0], math.sin(a) + b),
        f"obs={pn!r}",
    )

    pa = sem.get("prune_all_dead") or {}
    record(
        "dce_semantics.prune_all_dead",
        pa.get("is_same") is False
        and pa.get("used_inputs") == [False, False]
        and pa.get("n_invars") == 0
        and pa.get("n_outvars") == 0
        and pa.get("n_eqns") == 0,
        f"obs={pa!r}",
    )

    pc = sem.get("prune_cond_nontrivial") or {}
    pc_ev = pc.get("eval_result") or []
    expected_cond_val = math.sin(a) if a > 0 else math.cos(a)
    record(
        "dce_semantics.prune_cond_nontrivial",
        pc.get("is_same") is False
        and pc.get("used_inputs") == [True, False]
        and pc.get("orig_n_invars") == 2
        and pc.get("n_invars") == 1
        and pc.get("n_outvars") == 1
        and len(pc_ev) == 1
        and _approx_equal(pc_ev[0], expected_cond_val),
        f"obs={pc!r}",
    )

    # 3. Weakref GC reclamation across core, pjit, closed_call, and live arrays
    gcr = full_obs.get("gc_reclamation") or {}
    core_trials = gcr.get("core_dce") or []
    record(
        "gc_reclamation.core_dce",
        len(core_trials) == 3
        and all(
            t.get("noop_is_same") is True
            and t.get("used_inputs") == [True, True]
            and t.get("reclaimed") is True
            for t in core_trials
        ),
        f"trials={core_trials!r}",
    )

    pjit_trials = gcr.get("pjit_dce") or []
    record(
        "gc_reclamation.pjit_dce",
        len(pjit_trials) == 3
        and all(
            t.get("inner_is_same") is True
            and t.get("inner_reclaimed") is True
            and t.get("outer_reclaimed") is True
            for t in pjit_trials
        ),
        f"trials={pjit_trials!r}",
    )

    cc_trials = gcr.get("closed_call_dce") or []
    record(
        "gc_reclamation.closed_call_dce",
        len(cc_trials) == 3
        and all(
            t.get("inner_is_same") is True and t.get("inner_reclaimed") is True
            for t in cc_trials
        ),
        f"trials={cc_trials!r}",
    )

    cond_la = gcr.get("cond_live_arrays") or {}
    before = cond_la.get("before")
    after_list = cond_la.get("after_each_iter") or []
    vals = cond_la.get("values") or []
    expected_vals = [a + step + 1.0 for step in range(4)]
    record(
        "gc_reclamation.cond_live_arrays",
        isinstance(before, int)
        and len(after_list) == 4
        and all(isinstance(v, int) and v <= before for v in after_list)
        and len(vals) == 4
        and all(_approx_equal(float(va), ve) for va, ve in zip(vals, expected_vals)),
        f"before={before!r} after={after_list!r} vals={vals!r}",
    )

    # 4. Cache consistency / no-degradation sanity
    cs = full_obs.get("cache_sanity") or {}
    record(
        "cache_sanity.noop_repeated_identity",
        cs.get("noop_repeat_all_same") is True
        and cs.get("noop_repeat_used_inputs") == [[True, True]] * 5,
        f"obs={cs!r}",
    )
    record(
        "cache_sanity.non_noop_cache_preserved",
        cs.get("pruned_is_not_orig") is True
        and cs.get("same_cached_pruned_obj") is True
        and cs.get("pruned_used_inputs_1") == [True, True]
        and cs.get("pruned_used_inputs_2") == [True, True],
        f"obs={cs!r}",
    )

    return checks


def _cleanup_readonly_tree(path: Path) -> None:
    if not path.exists():
        return
    for root, dirs, _files in os.walk(path, topdown=True):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for d in dirs:
            try:
                os.chmod(Path(root) / d, 0o700)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--agent-user", default="agent")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    reward_txt = output_dir / "reward.txt"
    summary_path = output_dir / "verifier-summary.json"
    agent_uid = pwd.getpwnam(args.agent_user).pw_uid

    snap_root = Path(tempfile.mkdtemp(prefix="jax-candidate-snap-"))
    reward = 0
    summary: dict[str, Any] = {"reward": 0, "checks": [], "error": None}

    try:
        # Step 1: Convergently stop all leftover agent processes before snapshotting.
        cleanup_before = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        summary["cleanup_before"] = cleanup_before

        # Step 2: Safely snapshot only /workspace/jax/jax into a read-only root-owned dir.
        snap_root.chmod(0o755)
        snap_jax = snap_root / "jax"
        snap_info = verifier_lib.copy_tree_nofollow(
            args.repo / "jax", snap_jax, strict=True
        )
        summary["snapshot"] = snap_info

        # Step 3: Generate randomized inputs and run unprivileged observation workers.
        inputs = _generate_inputs()
        worker_env = {"JAX_PLATFORMS": "cpu"}

        fresh_res = verifier_lib.run_unprivileged_observation_worker(
            args.worker,
            snap_root,
            {"mode": "fresh_lower"},
            python_bin="/usr/local/bin/python",
            timeout_sec=180,
            unpriv_uid=65534,
            unpriv_gid=65534,
            extra_env=worker_env,
            required_keys=("run_nonce", "jax_file", "jaxlib_file", "platforms", "fresh_lowerings"),
        )
        full_res = verifier_lib.run_unprivileged_observation_worker(
            args.worker,
            snap_root,
            {"mode": "full", **inputs},
            python_bin="/usr/local/bin/python",
            timeout_sec=240,
            unpriv_uid=65534,
            unpriv_gid=65534,
            extra_env=worker_env,
            required_keys=(
                "run_nonce",
                "jax_file",
                "jaxlib_file",
                "platforms",
                "determinism",
                "dce_semantics",
                "gc_reclamation",
                "cache_sanity",
            ),
        )

        # Step 4: Verify no agent processes survived or respawned during grading.
        cleanup_after = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        summary["cleanup_after"] = cleanup_after

        # Step 5: Grade raw observations strictly in trusted root parent.
        checks = _check_all(
            snap_jax,
            inputs,
            fresh_res["observations"],
            full_res["observations"],
        )
        summary["checks"] = [
            {"name": name, "passed": ok, "detail": detail}
            for name, ok, detail in checks
        ]
        all_passed = bool(checks) and all(ok for _, ok, _ in checks)
        reward = 1 if all_passed else 0
        summary["reward"] = reward

        passed_count = sum(1 for _, ok, _ in checks if ok)
        print(f"VERIFIER SUMMARY: {passed_count}/{len(checks)} checks passed -> reward={reward}")
        for name, ok, detail in checks:
            status = "PASS" if ok else "FAIL"
            if not ok:
                print(f"  [{status}] {name}: {detail}")
            else:
                print(f"  [{status}] {name}")
    except Exception as exc:
        reward = 0
        summary["reward"] = 0
        summary["error"] = f"{type(exc).__name__}: {exc}"
        print(f"VERIFIER ERROR (fail-closed reward=0): {summary['error']}", file=sys.stderr)
    finally:
        _cleanup_readonly_tree(snap_root)
        try:
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.chmod(summary_path, 0o644)
        except OSError as exc:
            print(f"WARNING: failed to write {summary_path}: {exc}", file=sys.stderr)
        verifier_lib.write_reward_atomic(reward_txt, reward, also_write_json=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
