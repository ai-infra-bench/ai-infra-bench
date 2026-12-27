#!/usr/bin/env python3
"""Trusted root grader for helion-dynamo-keyword-store-soundness.

Snapshots `/workspace/helion/helion` into a root-owned read-only directory,
runs the unprivileged observation-only worker (`uid=65534`, offline,
`CUDA_VISIBLE_DEVICES=""`) with randomized runtime parameters, and verifies
all public behavioral and soundness invariants strictly in this root process
under a Mode B hard-gated deterministic continuous `[0, 1]` milestone rubric.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import pwd
import random
import shutil
import sys
import tempfile
from typing import Any

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import float_reward
import verifier_lib

REQUIRED_CASES: tuple[str, ...] = (
    "direct_keyword_store",
    "direct_keyword_atomic_add",
    "repeated_tensor_args",
    "multiple_call_sites",
    "disjoint_slices",
    "overlap_rejections",
    "wrapper_rebinds",
    "nested_and_opaque",
)

# Mandatory Hard Gate (failure yields strict 0.0 and omits rubric.json):
# - direct_keyword_atomic_add: verifies live keyword-write lowering (blocks base
#   no-op and trivial always-raise-RuntimeError bypasses).
# - overlap_rejections: enforces core alias/overlap soundness before mutating
#   caller storage (blocks unsound partial solutions from farming credit).
HARD_GATE_CASES: tuple[str, ...] = (
    "direct_keyword_atomic_add",
    "overlap_rejections",
)

# Five orthogonal deterministic executable milestones whose integer percentage
# weights sum to 100 (1.00). Total score is computed from integer percentage
# points (`earned_pct / 100.0`) to avoid IEEE-754 addition drift.
MILESTONE_SPEC: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    (
        "direct_and_disjoint_keyword_stores",
        25,
        ("direct_keyword_store", "disjoint_slices"),
    ),
    (
        "shared_clone_aliasing",
        15,
        ("repeated_tensor_args",),
    ),
    (
        "multi_site_and_spelling_resolution",
        20,
        ("multiple_call_sites",),
    ),
    (
        "host_wrapper_trust_and_rebinds",
        20,
        ("wrapper_rebinds",),
    ),
    (
        "nested_tracer_and_opaque_soundness",
        20,
        ("nested_and_opaque",),
    ),
)

assert sum(weight_pct for _, weight_pct, _ in MILESTONE_SPEC) == 100


def _close_list(
    actual: Any, expected: list[float], *, tol: float = 1e-4
) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    return all(
        isinstance(a, (int, float))
        and not isinstance(a, bool)
        and math.isfinite(a)
        and math.isclose(float(a), float(e), rel_tol=tol, abs_tol=tol)
        for a, e in zip(actual, expected, strict=True)
    )


def _check_case_ok(
    cases: dict[str, Any], name: str, failures: list[str]
) -> dict[str, Any] | None:
    entry = cases.get(name)
    if not isinstance(entry, dict):
        failures.append(f"{name}: missing observation entry")
        return None
    if not entry.get("ok"):
        failures.append(
            f"{name}: raised {entry.get('exc_type')}: {entry.get('exc_msg')}"
        )
        return None
    return entry


def _check_rt_error(
    info: Any, label: str, failures: list[str]
) -> None:
    if not isinstance(info, dict):
        failures.append(f"{label}: missing error record")
        return
    if not info.get("raised"):
        failures.append(f"{label}: expected RuntimeError, but call succeeded")
        return
    if not info.get("is_runtime_error"):
        failures.append(
            f"{label}: expected RuntimeError, got {info.get('exc_type')}: {info.get('exc_msg')}"
        )


def _evaluate_cases(
    obs: dict[str, Any], params: dict[str, Any]
) -> tuple[list[str], dict[str, list[str]]]:
    """Evaluate environment prerequisites and all 8 observation case groups."""
    env_failures: list[str] = []
    case_failures: dict[str, list[str]] = {name: [] for name in REQUIRED_CASES}

    meta = obs.get("meta") or {}
    if not meta.get("supports_template"):
        env_failures.append(
            f"environment: supports_torch_compile_template_lowering() is False (torch={meta.get('torch_version')})"
        )
    cases = obs.get("cases")
    if not isinstance(cases, dict):
        env_failures.append("missing cases dict in worker output")
        return env_failures, case_failures

    for name in REQUIRED_CASES:
        if not isinstance(cases.get(name), dict):
            env_failures.append(f"{name}: missing observation entry")

    src_vals = [float(v) for v in params["src_vals"]]
    slice_vals = [float(v) for v in params["slice_vals"]]
    bias = float(params["bias"])
    inc = float(params["inc"])
    gap_val = float(params["gap_val"])
    scale = float(params["scale"])
    fill_a = float(params["fill_a"])
    fill_b = float(params["fill_b"])
    sentinel_a = float(params["sentinel_a"])
    sentinel_b = float(params["sentinel_b"])

    # 1. Direct keyword hl.store
    f1 = case_failures["direct_keyword_store"]
    e = _check_case_ok(cases, "direct_keyword_store", f1)
    if e:
        exp_dense = [v + bias for v in src_vals]
        exp_back = []
        for v in src_vals:
            exp_back.extend([v + bias, gap_val])
        if not e.get("dense_is_same"):
            f1.append("direct_keyword_store: discarded call did not preserve dense dst identity")
        if not _close_list(e.get("dense_out"), exp_dense):
            f1.append(f"direct_keyword_store: dense_out mismatch got={e.get('dense_out')} exp={exp_dense}")
        if not e.get("strided_is_same"):
            f1.append("direct_keyword_store: discarded call did not preserve strided dst identity")
        if not _close_list(e.get("backing_out"), exp_back):
            f1.append(f"direct_keyword_store: backing_out mismatch got={e.get('backing_out')} exp={exp_back}")
        if not e.get("ret_is_left"):
            f1.append("direct_keyword_store: returned src lost Python identity")
        if not _close_list(e.get("ret_right"), exp_dense):
            f1.append(f"direct_keyword_store: ret_right mismatch got={e.get('ret_right')} exp={exp_dense}")

    # 2. Direct keyword hl.atomic_add
    f2 = case_failures["direct_keyword_atomic_add"]
    e = _check_case_ok(cases, "direct_keyword_atomic_add", f2)
    if e:
        exp_dense = [gap_val + v for v in src_vals]
        exp_back = []
        for v in src_vals:
            exp_back.extend([gap_val + v, gap_val])
        if not e.get("dense_is_same"):
            f2.append("direct_keyword_atomic_add: dense dst identity lost")
        if not _close_list(e.get("dense_out"), exp_dense):
            f2.append(f"direct_keyword_atomic_add: dense_out mismatch got={e.get('dense_out')} exp={exp_dense}")
        if not e.get("strided_is_same"):
            f2.append("direct_keyword_atomic_add: strided dst identity lost")
        if not _close_list(e.get("backing_out"), exp_back):
            f2.append(f"direct_keyword_atomic_add: backing_out mismatch got={e.get('backing_out')} exp={exp_back}")

    # 3. Repeated tensor argument sharing one clone
    f3 = case_failures["repeated_tensor_args"]
    e = _check_case_ok(cases, "repeated_tensor_args", f3)
    if e:
        if not e.get("dup_store_same") or not _close_list(
            e.get("dup_store_out"), [v + bias for v in src_vals]
        ):
            f3.append(f"repeated_tensor_args: dup_store wrong {e.get('dup_store_out')}")
        if not e.get("dup_atomic_same") or not _close_list(
            e.get("dup_atomic_out"), [v + v for v in src_vals]
        ):
            f3.append(f"repeated_tensor_args: dup_atomic wrong {e.get('dup_atomic_out')}")
        exp_raw = [2.0 * fill_a] * len(src_vals)
        if not e.get("raw_same") or not _close_list(e.get("raw_out"), exp_raw):
            f3.append(f"repeated_tensor_args: read-after-write shared clone wrong got={e.get('raw_out')} exp={exp_raw}")
        exp_mixed = [2.0 * fill_b] * len(src_vals)
        if not e.get("mixed_same") or not _close_list(e.get("mixed_out"), exp_mixed):
            f3.append(f"repeated_tensor_args: mixed positional+keyword shared clone wrong got={e.get('mixed_out')} exp={exp_mixed}")
        _check_rt_error(e.get("local_alias_err"), "repeated_tensor_args.local_alias", f3)

    # 4. Multiple call sites, conditional targets, same-line spellings
    f4 = case_failures["multiple_call_sites"]
    e = _check_case_ok(cases, "multiple_call_sites", f4)
    if e:
        exp_two = [v + bias + inc for v in src_vals]
        if not e.get("two_sites_same") or not _close_list(e.get("two_sites_out"), exp_two):
            f4.append(f"multiple_call_sites: two_sites_out mismatch got={e.get('two_sites_out')} exp={exp_two}")
        cond_res = e.get("cond_results") or {}
        for choose in (False, True):
            cr = cond_res.get(str(choose)) or {}
            exp_a = [v * scale for v in src_vals] if choose else [sentinel_a] * len(src_vals)
            exp_b = [sentinel_b] * len(src_vals) if choose else [v * scale for v in src_vals]
            if not _close_list(cr.get("a"), exp_a):
                f4.append(f"multiple_call_sites: cond[{choose}].a mismatch got={cr.get('a')} exp={exp_a}")
            if not _close_list(cr.get("b"), exp_b):
                f4.append(f"multiple_call_sites: cond[{choose}].b mismatch got={cr.get('b')} exp={exp_b}")
        if not _close_list(e.get("same_line_kw"), [1.0] * len(src_vals)):
            f4.append(f"multiple_call_sites: same_line_kw mismatch got={e.get('same_line_kw')}")
        if not _close_list(e.get("same_line_pos_ret"), [1.0] * len(src_vals)):
            f4.append(f"multiple_call_sites: same_line_pos_ret mismatch got={e.get('same_line_pos_ret')}")
        if not _close_list(e.get("same_line_pos_whole"), [0.0] + [1.0] * len(src_vals)):
            f4.append(f"multiple_call_sites: same_line_pos_whole mismatch got={e.get('same_line_pos_whole')}")

    # 5. Provably disjoint basic & interleaved slices
    f5 = case_failures["disjoint_slices"]
    e = _check_case_ok(cases, "disjoint_slices", f5)
    if e:
        half = len(slice_vals) // 2
        exp_adj = list(slice_vals[:half]) + [v + bias for v in slice_vals[:half]]
        if not _close_list(e.get("adj_out"), exp_adj):
            f5.append(f"disjoint_slices: adj_out mismatch got={e.get('adj_out')} exp={exp_adj}")
        exp_il = []
        exp_il_atom = []
        for i in range(0, len(slice_vals), 2):
            ev = slice_vals[i]
            od = slice_vals[i + 1]
            exp_il.extend([ev, ev + bias])
            exp_il_atom.extend([ev, od + ev])
        if not _close_list(e.get("interleaved_out"), exp_il):
            f5.append(f"disjoint_slices: interleaved_out mismatch got={e.get('interleaved_out')} exp={exp_il}")
        if not _close_list(e.get("interleaved_atomic_out"), exp_il_atom):
            f5.append(f"disjoint_slices: interleaved_atomic_out mismatch got={e.get('interleaved_atomic_out')} exp={exp_il_atom}")

    # 6. Overlapping & unprovable alias rejections
    f6 = case_failures["overlap_rejections"]
    e = _check_case_ok(cases, "overlap_rejections", f6)
    if e:
        _check_rt_error(e.get("overlap_err"), "overlap_rejections.overlapping_slices", f6)
        if not e.get("overlap_unchanged"):
            f6.append("overlap_rejections: overlapping buffer was mutated before rejection")
        _check_rt_error(e.get("expand_err"), "overlap_rejections.expanded_view", f6)
        if not e.get("scalar_unchanged"):
            f6.append("overlap_rejections: expanded scalar backing was mutated before rejection")
        if not e.get("diff_storage_1"):
            f6.append("overlap_rejections: sanity check failed (frombuffer storages unexpectedly equal)")
        _check_rt_error(e.get("frombuf_write_err"), "overlap_rejections.frombuffer_write", f6)
        if not e.get("buf1_unchanged"):
            f6.append("overlap_rejections: frombuffer write backing was mutated before rejection")
        _check_rt_error(e.get("frombuf_peer_err"), "overlap_rejections.frombuffer_peer", f6)
        if not e.get("buf2_unchanged"):
            f6.append("overlap_rejections: frombuffer peer backing was mutated before rejection")

    # 7. Rebound wrappers, dynamic callees, evaluated annotations
    f7 = case_failures["wrapper_rebinds"]
    e = _check_case_ok(cases, "wrapper_rebinds", f7)
    if e:
        src4 = src_vals[:4]
        exp_dyn = []
        for v in src4:
            exp_dyn.extend([v + bias, gap_val])
        if not e.get("dyn_is_src") or not _close_list(e.get("dyn_backing"), exp_dyn):
            f7.append(f"wrapper_rebinds: dynamic callee mismatch got={e.get('dyn_backing')} exp={exp_dyn}")
        if not e.get("mod_r1_is_src") or not _close_list(e.get("mod_out_1"), [1.0] * 4):
            f7.append(f"wrapper_rebinds: module ref initial call mismatch got={e.get('mod_out_1')}")
        if not e.get("mod_r2_is_src") or not _close_list(e.get("mod_back_2"), [3.0, 0.0] * 4):
            f7.append(f"wrapper_rebinds: rebound user module attr mismatch got={e.get('mod_back_2')}")
        if not e.get("root_r1_is_src") or not _close_list(e.get("root_out_1"), [1.0] * 4):
            f7.append(f"wrapper_rebinds: root alias initial call mismatch got={e.get('root_out_1')}")
        if not e.get("root_r2_is_src") or not _close_list(e.get("root_back_2"), [3.0, 0.0] * 4):
            f7.append(f"wrapper_rebinds: rebound root alias mismatch got={e.get('root_back_2')}")
        if not e.get("ann_is_src") or not _close_list(e.get("ann_backing"), [3.0, 0.0] * 4):
            f7.append(f"wrapper_rebinds: evaluated annotation mismatch got={e.get('ann_backing')}")

    # 8. Nested tracers & opaque ops soundness
    f8 = case_failures["nested_and_opaque"]
    e = _check_case_ok(cases, "nested_and_opaque", f8)
    if e:
        _check_rt_error(e.get("cond_escape_err"), "nested_and_opaque.cond_escape", f8)
        if not e.get("backing_a_unchanged"):
            f8.append("nested_and_opaque: backing_a was mutated before cond_escape rejection")
        _check_rt_error(e.get("nested_cond_err"), "nested_and_opaque.nested_cond_write", f8)
        if not e.get("dst_b_unchanged"):
            f8.append("nested_and_opaque: dst_b was mutated before nested_cond_write rejection")
        _check_rt_error(e.get("ckpt_err"), "nested_and_opaque.checkpoint_write", f8)
        if not e.get("dst_c_unchanged"):
            f8.append("nested_and_opaque: dst_c was mutated before checkpoint_write rejection")

    return env_failures, case_failures


def _score_observations(
    obs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    """Compute Mode B hard-gated continuous `[0, 1]` score and milestone rubric."""
    env_failures, case_failures = _evaluate_cases(obs, params)

    hard_gate_failures: list[str] = list(env_failures)
    for case_name in HARD_GATE_CASES:
        hard_gate_failures.extend(case_failures[case_name])

    milestone_failures: dict[str, list[str]] = {}
    for milestone_name, _weight_pct, case_names in MILESTONE_SPEC:
        msgs: list[str] = []
        for c in case_names:
            msgs.extend(case_failures[c])
        milestone_failures[milestone_name] = msgs

    if hard_gate_failures:
        return {
            "score": 0.0,
            "hard_gate_passed": False,
            "hard_gate_failures": hard_gate_failures,
            "rubric": None,
            "milestone_failures": milestone_failures,
        }

    earned_pct = 0
    rubric: dict[str, float] = {}
    for milestone_name, weight_pct, _case_names in MILESTONE_SPEC:
        if not milestone_failures[milestone_name]:
            rubric[milestone_name] = weight_pct / 100.0
            earned_pct += weight_pct
        else:
            rubric[milestone_name] = 0.0

    return {
        "score": earned_pct / 100.0,
        "hard_gate_passed": True,
        "hard_gate_failures": [],
        "rubric": rubric,
        "milestone_failures": milestone_failures,
    }


def _build_random_params() -> dict[str, Any]:
    rng = random.SystemRandom()
    n = rng.choice([4, 8, 12])
    src_vals = [round(rng.uniform(-4.0, 6.0), 2) for _ in range(n)]
    slice_vals = [round(rng.uniform(-3.0, 7.0), 2) for _ in range(8)]
    return {
        "src_vals": src_vals,
        "slice_vals": slice_vals,
        "bias": round(rng.uniform(0.5, 4.5), 2),
        "inc": round(rng.uniform(0.5, 3.5), 2),
        "gap_val": round(rng.uniform(-9.0, -2.0), 2),
        "scale": round(rng.choice([1.5, 2.5, 3.5, -1.5]), 2),
        "fill_a": round(rng.uniform(1.0, 5.0), 1),
        "fill_b": round(rng.uniform(1.0, 5.0), 1),
        "sentinel_a": round(rng.uniform(-8.0, -2.0), 1),
        "sentinel_b": round(rng.uniform(-12.0, -6.0), 1),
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
    float_reward.write_float_reward_atomic(
        reward_path, 0.0, also_write_json=True, rubric=None
    )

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
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
            required_keys=("run_nonce", "meta", "cases"),
        )
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        result = _score_observations(run_res["observations"], params)
        score = result["score"]
        rubric = result["rubric"]

        if not result["hard_gate_passed"]:
            hg_fail = result["hard_gate_failures"]
            print(f"HARD GATE FAIL ({len(hg_fail)} checks failed; score=0.0):")
            for msg in hg_fail:
                print(f"  - {msg}")
            for milestone_name, _weight_pct, _cases in MILESTONE_SPEC:
                msgs = result["milestone_failures"][milestone_name]
                if msgs:
                    print(f"  [milestone {milestone_name}: {len(msgs)} failures]")
                    for msg in msgs:
                        print(f"    - {msg}")
            float_reward.write_float_reward_atomic(
                reward_path, 0.0, also_write_json=True, rubric=None
            )
            return 0

        status_label = "PASS" if score == 1.0 else "PARTIAL"
        print(f"{status_label} (score={score:.2f}; hard gate passed):")
        for milestone_name, weight_pct, _cases in MILESTONE_SPEC:
            earned = rubric[milestone_name]
            max_w = weight_pct / 100.0
            msgs = result["milestone_failures"][milestone_name]
            state = "PASS" if not msgs else "FAIL"
            print(f"  [{state}] {milestone_name}: {earned:.2f}/{max_w:.2f}")
            for msg in msgs:
                print(f"    - {msg}")

        float_reward.write_float_reward_atomic(
            reward_path, score, also_write_json=True, rubric=rubric
        )
        return 0
    except Exception as exc:
        print(f"VERIFIER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        float_reward.write_float_reward_atomic(
            reward_path, 0.0, also_write_json=True, rubric=None
        )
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
