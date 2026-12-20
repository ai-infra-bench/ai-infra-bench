#!/usr/bin/env python3
"""Trusted root-only grader for helion-standalone-triton-aot-export.

Never imports candidate code. Performs convergent agent-process cleanup,
read-only O_NOFOLLOW snapshotting of `/workspace/helion/helion`, unprivileged
uid=65534 observation execution, root-side expected-value grading, and atomic
0/1 reward publication.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import pwd
import secrets
import shutil
import sys
import tempfile
from typing import Any

# /tests is root-owned (0700/0600) by test.sh before this script runs.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib  # noqa: E402

REQUIRED_CASES = (
    "helper_embedding",
    "helper_unsupported_direct",
    "helper_unsupported_with_device_error",
    "helper_unsupported_with_alias",
    "helper_unsupported_class_fallback",
    "helper_non_global",
    "extended_arg_unsupported",
    "extended_arg_device_error",
    "extended_arg_full_attr",
    "extended_arg_bare_alias",
    "host_and_runtime_helpers",
    "hl_postponed_ok",
    "hl_class_fallback_rejected",
    "aot_literals_and_attrs",
    "aot_fstrings",
    "aot_distinct_device_names",
    "aot_cross_variant_reservation",
    "entrypoint_collision_module_def",
    "entrypoint_collision_local_var",
    "entrypoint_collision_param",
    "entrypoint_collision_annotation",
    "entrypoint_collision_class_attr",
    "entrypoint_collision_cross_variant_c1",
    "safe_class_attributes",
    "unsafe_class_read_before_assign",
    "unsafe_class_aug_assign",
    "unsafe_class_partial_branch",
    "unsafe_class_inlined_comp",
    "unsafe_class_delete_before_read",
    "unsafe_class_entrypoint_fallback",
    "existing_contracts",
    "differing_import_refused",
    "unsupported_runtime_helper_refused",
)

FULL_HELPER_FNS = (
    "device_error",
    "integer_full",
    "max_propagate_nan",
    "min_propagate_nan",
    "triton_wait_signal",
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_power_of_2(n: int) -> int:
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


def _expect_ok(cases: dict[str, Any], name: str, failures: list[str]) -> Any | None:
    entry = cases.get(name)
    if not isinstance(entry, dict):
        failures.append(f"{name}: missing observation entry")
        return None
    if not entry.get("ok"):
        failures.append(
            f"{name}: unexpected {entry.get('exc_type')}: {entry.get('exc_msg')}"
        )
        return None
    return entry.get("result")


def _expect_value_error(cases: dict[str, Any], name: str, failures: list[str]) -> None:
    entry = cases.get(name)
    if not isinstance(entry, dict):
        failures.append(f"{name}: missing observation entry")
        return
    if entry.get("ok"):
        failures.append(f"{name}: expected ValueError, got ok={entry.get('result')!r}")
        return
    if entry.get("exc_type") != "ValueError":
        failures.append(
            f"{name}: expected ValueError, got {entry.get('exc_type')}: {entry.get('exc_msg')}"
        )


def _check_minimal_device_error(summary: dict[str, Any], label: str, failures: list[str]) -> None:
    fns = set(summary.get("defined_functions", []))
    if "device_error" not in fns:
        failures.append(f"{label}: expected device_error definition, got {sorted(fns)}")
    extra = [f for f in FULL_HELPER_FNS if f != "device_error" and f in fns]
    if extra:
        failures.append(
            f"{label}: minimal device_error shim should not inline full helpers {extra}"
        )


def _check_full_helpers(summary: dict[str, Any], label: str, failures: list[str]) -> None:
    fns = set(summary.get("defined_functions", []))
    missing = [f for f in FULL_HELPER_FNS if f not in fns]
    if missing:
        failures.append(
            f"{label}: full helper module missing {missing} (got {sorted(fns)})"
        )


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
        failures.append(f"meta.torch_file not from system site-packages: {torch_file!r}")
    if not helion_file.startswith(str(snap_root / "helion") + "/"):
        failures.append(
            f"meta.helion_file not loaded from read-only snapshot: {helion_file!r}"
        )
    if meta.get("triton_in_sys_modules"):
        failures.append("meta: triton was imported during Triton-free export")

    cases = obs.get("cases")
    if not isinstance(cases, dict):
        return [*failures, "missing cases dictionary in worker output"]
    missing_cases = [c for c in REQUIRED_CASES if c not in cases]
    if missing_cases:
        failures.append(f"missing required observation cases: {missing_cases}")

    # 1. helper_embedding
    r = _expect_ok(cases, "helper_embedding", failures)
    if isinstance(r, dict):
        _check_minimal_device_error(r["minimal"], "helper_embedding.minimal", failures)
        _check_full_helpers(r["full_attr"], "helper_embedding.full_attr", failures)
        _check_full_helpers(r["bare_alias"], "helper_embedding.bare_alias", failures)
        _check_full_helpers(r["bare_arg"], "helper_embedding.bare_arg", failures)
        if r.get("standalone_has_helion_import"):
            failures.append("helper_embedding: standalone bare-alias file still imports helion")
        ex = r.get("alias_exec", {})
        for k in (
            "is_module",
            "alias_is_mod",
            "has_device_error",
            "has_integer_full",
            "has_max_propagate_nan",
            "has_min_propagate_nan",
            "has_triton_wait_signal",
            "fn_globals_is_mod_dict",
        ):
            if not ex.get(k):
                failures.append(f"helper_embedding.alias_exec.{k} was False ({ex})")

    # 2. Unsupported helper attrs
    for name in (
        "helper_unsupported_direct",
        "helper_unsupported_with_device_error",
        "helper_unsupported_with_alias",
        "helper_unsupported_class_fallback",
    ):
        _expect_value_error(cases, name, failures)

    # 3. Non-global occurrences ignored
    r = _expect_ok(cases, "helper_non_global", failures)
    if isinstance(r, dict):
        if r.get("lit_emb") != "":
            failures.append(f"helper_non_global: literal triggered embedding: {r.get('lit_emb')!r}")
        if r.get("param_emb") != "":
            failures.append(f"helper_non_global: param/closure triggered embedding: {r.get('param_emb')!r}")
        if r.get("cls_emb") != "":
            failures.append(f"helper_non_global: class-local binding triggered embedding: {r.get('cls_emb')!r}")
        if r.get("lit_res") != ["helion_triton_helpers.device_error", "helion_triton_helpers.size"]:
            failures.append(f"helper_non_global: literal result corrupted: {r.get('lit_res')!r}")
        if r.get("lit_has_helpers"):
            failures.append("helper_non_global: helion_triton_helpers present for literal-only kernel")
        if r.get("cls_res") != params["tag_a"].upper():
            failures.append(
                f"helper_non_global: class-local result mismatch: {r.get('cls_res')!r} != {params['tag_a'].upper()!r}"
            )
        if r.get("cls_has_helpers"):
            failures.append("helper_non_global: helion_triton_helpers present for class-local kernel")

    # 4. EXTENDED_ARG large function
    _expect_value_error(cases, "extended_arg_unsupported", failures)
    r = _expect_ok(cases, "extended_arg_device_error", failures)
    if isinstance(r, dict):
        _check_minimal_device_error(r, "extended_arg_device_error", failures)
    r = _expect_ok(cases, "extended_arg_full_attr", failures)
    if isinstance(r, dict):
        _check_full_helpers(r, "extended_arg_full_attr", failures)
    r = _expect_ok(cases, "extended_arg_bare_alias", failures)
    if isinstance(r, dict):
        _check_full_helpers(r, "extended_arg_bare_alias", failures)

    # 5. Host and runtime helpers
    r = _expect_ok(cases, "host_and_runtime_helpers", failures)
    if isinstance(r, dict):
        if not r.get("is_simple_namespace"):
            failures.append("host_and_runtime_helpers: helion is not a SimpleNamespace")
        if r.get("leaked_globals"):
            failures.append(f"host_and_runtime_helpers: leaked globals {r.get('leaked_globals')}")
        exp_cdiv = [_cdiv(a, b) for a, b in params["cdiv_pairs"]]
        exp_np2 = [_next_power_of_2(x) for x in params["np2_vals"]]
        exp_blk = [_next_power_of_2(_cdiv(a, b)) for a, b in params["cdiv_pairs"]]
        exp_grid = [len(range(a, b, s)) for a, b, s in params["grid_triples"]]
        if r.get("cdiv_out") != exp_cdiv:
            failures.append(f"host_and_runtime_helpers: cdiv mismatch {r.get('cdiv_out')} != {exp_cdiv}")
        if r.get("np2_out") != exp_np2:
            failures.append(f"host_and_runtime_helpers: next_power_of_2 mismatch {r.get('np2_out')} != {exp_np2}")
        if r.get("blk_out") != exp_blk:
            failures.append(f"host_and_runtime_helpers: block_size mismatch {r.get('blk_out')} != {exp_blk}")
        if r.get("grid_out") != exp_grid:
            failures.append(f"host_and_runtime_helpers: grid_size mismatch {r.get('grid_out')} != {exp_grid}")
        plain_fns = set(r.get("plain_shim_fns", []))
        if "cdiv" in plain_fns or "next_power_of_2" in plain_fns:
            failures.append(f"host_and_runtime_helpers: plain shim emitted unused host fns: {sorted(plain_fns)}")
        if r.get("aot_has_helion_import"):
            failures.append("host_and_runtime_helpers: multi-variant AOT file still imports helion")
        counts = r.get("aot_fn_counts", {})
        if counts.get("next_power_of_2") != 1 or counts.get("cdiv") != 1:
            failures.append(
                f"host_and_runtime_helpers: expected single shared cdiv/next_power_of_2, got counts={counts}"
            )
        exp_aot = [
            _next_power_of_2(_cdiv(65, 3)),
            _next_power_of_2(_cdiv(130, 3)),
            _next_power_of_2(_cdiv(65, 3)),
            _next_power_of_2(_cdiv(130, 3)),
        ]
        if r.get("aot_res") != exp_aot:
            failures.append(f"host_and_runtime_helpers: AOT results {r.get('aot_res')} != {exp_aot}")

    # 6. Postponed hl import pruning vs class fallback
    r = _expect_ok(cases, "hl_postponed_ok", failures)
    if isinstance(r, dict):
        if r.get("has_helion_import"):
            failures.append("hl_postponed_ok: import helion.language as hl was not pruned")
        if r.get("val") != "hl.constexpr":
            failures.append(f"hl_postponed_ok: unexpected annotation {r.get('val')!r}")
    _expect_value_error(cases, "hl_class_fallback_rejected", failures)

    # 7. Multi-variant literals, bytes, attrs, and locals
    r = _expect_ok(cases, "aot_literals_and_attrs", failures)
    if isinstance(r, dict):
        exp0 = [params["c0"], "_helion_fusion_op", "_TILE_N", "_helion_fusion_op", "_TILE_N", 3, params["tag_a"]]
        exp1 = [params["c1"], "_helion_fusion_op", "_TILE_N", "_helion_fusion_op", "_TILE_N", 3, params["tag_b"]]
        if r.get("out0") != exp0:
            failures.append(f"aot_literals_and_attrs: out0 {r.get('out0')!r} != {exp0!r}")
        if r.get("out1") != exp1:
            failures.append(f"aot_literals_and_attrs: out1 {r.get('out1')!r} != {exp1!r}")
        if not r.get("cute_kernels_distinct"):
            failures.append("aot_literals_and_attrs: _helion_cute_kernels variants were not distinct")
        if r.get("cute_kernel_0_val") != params["c0"] or r.get("cute_kernel_1_val") != params["c1"]:
            failures.append(
                f"aot_literals_and_attrs: cute_kernels values ({r.get('cute_kernel_0_val')}, {r.get('cute_kernel_1_val')}) "
                f"!= ({params['c0']}, {params['c1']})"
            )

    # 8. f-strings and '=' debug labels
    r = _expect_ok(cases, "aot_fstrings", failures)
    if isinstance(r, dict):
        exp_r0 = [
            f"{params['tag_a']}:{params['v0']}:{params['b0']}",
            f"SCALE={params['v0']}",
            f"cfg:_BLOCK_SIZE_0={params['b0']}",
            f"{params['v0']:04d}",
        ]
        exp_r1 = [
            f"{params['tag_b']}:{params['v1']}:{params['b1']}",
            f"SCALE={params['v1']}",
            f"cfg:_BLOCK_SIZE_0={params['b1']}",
            f"{params['v1']:04d}",
        ]
        if r.get("r0") != exp_r0:
            failures.append(f"aot_fstrings: r0 {r.get('r0')!r} != {exp_r0!r}")
        if r.get("r1") != exp_r1:
            failures.append(f"aot_fstrings: r1 {r.get('r1')!r} != {exp_r1!r}")

    # 9. Single variant distinct device names
    r = _expect_ok(cases, "aot_distinct_device_names", failures)
    if r is not None and r != [params["tag_a"], params["tag_b"], "third"]:
        failures.append(f"aot_distinct_device_names: got {r!r}")

    # 10. Cross-variant import & annotation reservation
    r = _expect_ok(cases, "aot_cross_variant_reservation", failures)
    if isinstance(r, dict):
        if r.get("r_first") != params["n0"] + params["n1"]:
            failures.append(
                f"aot_cross_variant_reservation: r_first {r.get('r_first')!r} != {params['n0'] + params['n1']}"
            )
        if r.get("r_second") != 4:
            failures.append(f"aot_cross_variant_reservation: r_second {r.get('r_second')!r} != 4")
        if r.get("ann0") != params["v0"] or r.get("ann1") != params["v1"]:
            failures.append(
                f"aot_cross_variant_reservation: annotations ({r.get('ann0')}, {r.get('ann1')}) != ({params['v0']}, {params['v1']})"
            )
        if r.get("p0") != 10 + params["v0"] or r.get("p1") != 10 + params["v1"]:
            failures.append(
                f"aot_cross_variant_reservation: pick ({r.get('p0')}, {r.get('p1')}) != ({10 + params['v0']}, {10 + params['v1']})"
            )

    # 11. Entrypoint collisions
    for subname in (
        "module_def",
        "local_var",
        "param",
        "annotation",
        "class_attr",
        "cross_variant_c1",
    ):
        _expect_value_error(cases, f"entrypoint_collision_{subname}", failures)

    # 12. Safe class attributes
    r = _expect_ok(cases, "safe_class_attributes", failures)
    if isinstance(r, dict):
        exp = {
            "res_a": params["v0"] + 1,
            "attr_a": params["v0"],
            "ann_a": "work",
            "res_b0": params["v0"] + 2 * params["step_fixed"],
            "res_b1": params["v1"] + 2 * params["step_fixed"],
            "box_step": params["step_fixed"],
            "box_ann": "STEP",
            "res_c0": params["v0"] + params["step_fixed"] + 1,
            "res_c1": params["v1"] + params["step_fixed"] + 1,
        }
        for k, v in exp.items():
            if r.get(k) != v:
                failures.append(f"safe_class_attributes.{k}: got {r.get(k)!r}, expected {v!r}")

    # 13. Unsafe class fallback reads rejected
    for subname in (
        "read_before_assign",
        "aug_assign",
        "partial_branch",
        "inlined_comp",
        "delete_before_read",
        "entrypoint_fallback",
    ):
        _expect_value_error(cases, f"unsafe_class_{subname}", failures)

    # 14. Existing contracts
    r = _expect_ok(cases, "existing_contracts", failures)
    if isinstance(r, dict):
        if r.get("r0") != [params["v0"], params["v0"] + 100]:
            failures.append(f"existing_contracts.r0: {r.get('r0')!r}")
        if r.get("r1") != [1 + params["v1"], params["v1"] + 100]:
            failures.append(f"existing_contracts.r1: {r.get('r1')!r}")
    _expect_value_error(cases, "differing_import_refused", failures)
    _expect_value_error(cases, "unsupported_runtime_helper_refused", failures)

    return failures


def _build_random_params() -> dict[str, Any]:
    rng = secrets.SystemRandom()
    c0 = rng.randint(17, 63)
    c1 = c0 + rng.randint(17, 63)
    v0 = rng.randint(11, 89)
    v1 = v0 + rng.randint(13, 79)
    b0 = rng.choice([16, 32, 64])
    b1 = b0 * 2
    return {
        "tag_a": f"alpha_{secrets.token_hex(3)}",
        "tag_b": f"beta_{secrets.token_hex(3)}",
        "c0": c0,
        "c1": c1,
        "v0": v0,
        "v1": v1,
        "b0": b0,
        "b1": b1,
        "n0": rng.randint(5, 40),
        "n1": rng.randint(5, 40),
        "step_fixed": rng.randint(10, 50),
        "cdiv_pairs": [(-1, 2), (0, 2), (1, 1), (3, 2), (16, 8), (65, 8), (v0, 3), (v1, 5)],
        "np2_vals": [-1, 0, 1, 3, 16, 64, 65, v0, v1],
        "grid_triples": [(1, 12, 3), (0, 17, 4), (5, 5, 2), (2, v1, 3)],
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
