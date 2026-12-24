#!/usr/bin/env python3
"""Trusted root-side verifier for inductor-dual-index-shared-body.

Security model:
- Convergently SIGKILLs all live non-exempt agent processes (#134) before reading
  or snapshotting the workspace.
- Snapshots /workspace/pytorch with O_NOFOLLOW + O_NONBLOCK + fstat into a root-owned
  read-only directory (no symlink/FIFO TOCTOU, no chmod on agent-owned trees).
- Runs observe.py unprivileged under setpriv + env -i + python3 -I.
- Performs 100% of grading/verdict computation here in the trusted root parent.
- Publishes atomic 0644 dual rewards (reward.txt + reward.json), failing closed to 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pwd
import re
import secrets
import shutil
import sys
import tempfile
from typing import Any

# Ensure sibling verifier_lib.py is importable under python3 -I.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib  # noqa: E402


def _check_blocks_clean(blocks: list[dict[str, Any]], label: str, failures: list[str]) -> None:
    if not blocks:
        failures.append(f"{label}: no Triton kernel definitions extracted")
        return
    for b in blocks:
        if not b.get("syntax_ok"):
            failures.append(f"{label}/{b['name']}: syntax error: {b.get('syntax_err')}")
        if b.get("bad_names"):
            failures.append(f"{label}/{b['name']}: leaked placeholder AST names: {b['bad_names']}")
        if b.get("raw_placeholder_hits"):
            failures.append(f"{label}/{b['name']}: leaked placeholder tokens: {b['raw_placeholder_hits']}")


def _check_sig_dtypes(blocks: list[dict[str, Any]], label: str, failures: list[str]) -> None:
    """Verify int32 kernels use i32 and int64 kernels use i64 for *numel signature args.

    Note: Inductor intentionally keeps symbolic ks* arguments as i64 even in int32
    kernels (see signature_of in triton_utils.py).
    """
    for b in blocks:
        sigs = b.get("sig_size_dtypes") or {}
        size_vals = [v for k, v in sigs.items() if k.endswith("numel") and v in ("i32", "i64")]
        if not size_vals:
            continue
        if b["is_i64"] and any(v != "i64" for v in size_vals):
            failures.append(f"{label}/{b['name']}: int64 kernel signature has non-i64 numel dtype: {sigs}")
        if b["is_i32"] and any(v != "i32" for v in size_vals):
            failures.append(f"{label}/{b['name']}: int32 kernel signature has non-i32 numel dtype: {sigs}")


def _check_isolation(snapshots: list[dict[str, Any]], label: str, failures: list[str], *, require_ws: bool = False) -> None:
    if not snapshots:
        failures.append(f"{label}: no dual-kernel pair captured at define time")
        return
    for idx, snap in enumerate(snapshots):
        for flag in (
            "distinct_kernel_obj",
            "distinct_body",
            "distinct_body_lines",
            "distinct_cse",
            "distinct_cse_cache",
            "distinct_args",
            "distinct_input_buffers",
            "distinct_workspace_list",
            "distinct_hint_overrides",
        ):
            if not snap.get(flag):
                failures.append(f"{label}[{idx}]: mutable state aliased ({flag}=False)")
        ws0 = [w for w in snap.get("ws0", []) if w is not None]
        ws1 = [w for w in snap.get("ws1", []) if w is not None]
        if require_ws and (not ws0 or not ws1):
            failures.append(f"{label}[{idx}]: expected workspace args on both versions, got ws0={ws0}, ws1={ws1}")
        if set(ws0) & set(ws1):
            failures.append(f"{label}[{idx}]: colliding WorkspaceArg outer_name across versions: {sorted(set(ws0) & set(ws1))}")


def _check_shared_op_pair(
    name: str,
    data: dict[str, Any],
    failures: list[str],
    *,
    allow_i32_redundant_cast: bool = False,
    strict_i64_body_match: bool = True,
) -> None:
    off = data["flag_off"]
    sep_same = data["sep_same_hints"]
    sh_same = data["shared_same_hints"]
    sh_def = data["shared_default_hints"]

    for tag, run in (
        ("flag_off", off),
        ("sep_same_hints", sep_same),
        ("shared_same_hints", sh_same),
        ("shared_default_hints", sh_def),
    ):
        _check_blocks_clean(run["blocks"], f"{name}.{tag}", failures)
        _check_sig_dtypes(run["blocks"], f"{name}.{tag}", failures)

    # Ensure dual-kernel generation actually triggered!
    if sh_def["num_i64"] == 0 or sep_same["num_i64"] == 0 or sh_same["num_i64"] == 0:
        failures.append(f"{name}: expected _i64_ dual kernel(s) (got def={sh_def['num_i64']}, sep={sep_same['num_i64']}, sh_same={sh_same['num_i64']})")
        return

    # Verify dual_index_dtype_shared_body=False preserves separate body generation.
    if sep_same["body_calls"] != len(sep_same["blocks"]):
        failures.append(
            f"{name}.sep_same_hints: expected separate body generation ({len(sep_same['blocks'])} calls), got {sep_same['body_calls']}"
        )

    # Verify shared=True generates body ONCE per dual kernel (none for int64 versions).
    expected_shared_calls = sh_def["num_other"]
    if sh_def["body_calls"] != expected_shared_calls:
        failures.append(
            f"{name}.shared_default_hints: expected {expected_shared_calls} body calls (shared once), got {sh_def['body_calls']}"
        )
    if sh_same["body_calls"] != sh_same["num_other"]:
        failures.append(
            f"{name}.shared_same_hints: expected {sh_same['num_other']} body calls (shared once), got {sh_same['body_calls']}"
        )

    # Verify metrics.generated_kernel_count tracks ALL leaf kernels (both int32 and int64).
    if sh_def["generated_kernel_count"] != len(sh_def["blocks"]):
        failures.append(
            f"{name}.shared_default_hints: generated_kernel_count={sh_def['generated_kernel_count']} != emitted kernels={len(sh_def['blocks'])}"
        )

    # Verify int64 kernel actually widened index arithmetic to tl.int64.
    if not any(b["has_tl_int64"] for b in sh_def["blocks"] if b["is_i64"]):
        failures.append(f"{name}.shared_default_hints: int64 kernel body contains no tl.int64")

    # Verify int32 kernel matches flag_off kernel source (unless explicit int32 value cast exception).
    if not allow_i32_redundant_cast:
        off_norm = sorted(b["norm_full"] for b in off["blocks"])
        sh_i32_norm = sorted(b["norm_full"] for b in sh_def["blocks"] if not b["is_i64"])
        if sh_i32_norm != off_norm:
            failures.append(f"{name}.shared_default_hints: int32 kernel source differs from dual_index_dtype_kernels=False")

    # Verify int64 kernel under identical hints matches separate int64 generation (up to tmp names)
    # on ops where PyTorch guarantees identical emitted structure (cat/arange index expressions can
    # vary cosmetically in redundant .to(tl.int64) casts when shared).
    if strict_i64_body_match:
        sep_i64_bodies = sorted(b["norm_body"] for b in sep_same["blocks"] if b["is_i64"])
        sh_i64_bodies = sorted(b["norm_body"] for b in sh_same["blocks"] if b["is_i64"])
        if sh_i64_bodies != sep_i64_bodies:
            failures.append(f"{name}.shared_same_hints: int64 kernel body differs from separate generation under same hints")

    # Verify mutable state & hint isolation across the two versions.
    _check_isolation(sh_def["defined_snapshots"], f"{name}.shared_default_hints", failures)


def _check_must_fallback(name: str, run: dict[str, Any], failures: list[str], *, require_probe_fired: bool = False) -> None:
    if require_probe_fired and not run.get("probe_fired"):
        failures.append(f"{name}: probe did not fire")
        return
    _check_blocks_clean(run["blocks"], name, failures)
    _check_sig_dtypes(run["blocks"], name, failures)
    if run["num_i64"] == 0:
        failures.append(f"{name}: expected at least one _i64_ kernel")
        return
    # Must generate body separately for int32 and int64 versions.
    if run["body_calls"] < len(run["blocks"]):
        failures.append(
            f"{name}: expected fallback to separate body generation (>= {len(run['blocks'])} calls), got {run['body_calls']}"
        )


def _check_must_share(name: str, run: dict[str, Any], failures: list[str], *, require_probe_fired: bool = False) -> None:
    if require_probe_fired and not run.get("probe_fired"):
        failures.append(f"{name}: probe did not fire")
        return
    _check_blocks_clean(run["blocks"], name, failures)
    _check_sig_dtypes(run["blocks"], name, failures)
    if run["num_i64"] == 0:
        failures.append(f"{name}: expected at least one _i64_ kernel")
        return
    if run["body_calls"] != run["num_other"]:
        failures.append(
            f"{name}: expected body to be reused ({run['num_other']} calls), got {run['body_calls']}"
        )


def _grade_observations(obs: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []

    if not obs.get("config_default_present"):
        failures.append("missing torch._inductor.config.dual_index_dtype_shared_body")
    elif obs.get("config_default_value") is not True:
        failures.append(
            f"config.dual_index_dtype_shared_body must default to True, got {obs.get('config_default_value')!r}"
        )

    errors = obs.get("errors") or {}
    if errors:
        seen_msgs: set[str] = set()
        for k, msg in sorted(errors.items()):
            first_line = msg.splitlines()[0]
            failures.append(f"scenario {k} raised exception: {first_line}")
            if first_line not in seen_msgs and len(seen_msgs) < 4:
                seen_msgs.add(first_line)
                print(f"[verifier] traceback ({k}):\n{msg}", flush=True)

    sc = obs.get("scenarios") or {}

    # Group 1: Shared-body end-to-end dual-kernel codegen.
    for op_name, strict_i64 in (
        ("pointwise", True),
        ("cat_ge_where", False),
        ("softmax_reduction", True),
        ("layer_norm", True),
        ("index_sum_explicit_int64", False),
        ("z_grid_3d", True),
    ):
        if op_name in sc:
            _check_shared_op_pair(
                op_name,
                sc[op_name],
                failures,
                allow_i32_redundant_cast=False,
                strict_i64_body_match=strict_i64,
            )
        elif op_name not in errors:
            failures.append(f"missing scenario {op_name}")

    if "index_and_int32_value" in sc:
        _check_shared_op_pair(
            "index_and_int32_value",
            sc["index_and_int32_value"],
            failures,
            allow_i32_redundant_cast=True,
            strict_i64_body_match=False,
        )
    elif "index_and_int32_value" not in errors:
        failures.append("missing scenario index_and_int32_value")

    # Group 2: Mandatory fallback scenarios.
    if "fallback_argmax" in sc:
        arg_run = sc["fallback_argmax"]
        _check_must_fallback("fallback_argmax", arg_run, failures)
        i32_blocks = [b for b in arg_run["blocks"] if b["is_i32"]]
        i64_blocks = [b for b in arg_run["blocks"] if b["is_i64"]]
        if not any(b["has_tl_int32"] for b in i32_blocks):
            failures.append("fallback_argmax: int32 kernel missing tl.int32")
        if not any(b["has_tl_int64"] for b in i64_blocks):
            failures.append("fallback_argmax: int64 kernel missing tl.int64")

    for fb_name, req_probe in (
        ("fallback_unknown_kernel_attr", False),
        ("fallback_block_ptr", False),
        ("fallback_multi_kernel", False),
        ("probe_non_agnostic_floordiv", True),
        ("probe_multihop_bitwise_and", True),
        ("probe_where_rhs_propagates", True),
        ("probe_where_lhs_propagates", True),
        ("probe_store_index_derived", True),
        ("probe_to_dtype_index_derived", True),
        ("probe_mask_narrowing_oob_fallback", True),
    ):
        if fb_name in sc:
            _check_must_fallback(fb_name, sc[fb_name], failures, require_probe_fired=req_probe)
            if fb_name == "fallback_multi_kernel" and len(sc[fb_name]["blocks"]) < 4:
                failures.append(
                    f"fallback_multi_kernel: expected real MultiKernel (>= 4 leaf blocks), got {len(sc[fb_name]['blocks'])}"
                )
        elif fb_name not in errors:
            failures.append(f"missing scenario {fb_name}")

    # Group 3: Provenance precision (must remain reusable!).
    for sh_name in (
        "probe_cmp_bool_not_derived",
        "probe_where_neither_reusable",
        "probe_widened_int64_reusable",
        "probe_mask_narrowing_inrange_reusable",
    ):
        if sh_name in sc:
            _check_must_share(sh_name, sc[sh_name], failures, require_probe_fired=True)
        elif sh_name not in errors:
            failures.append(f"missing scenario {sh_name}")

    # Group 4: Explicit value_expr width preservation.
    if "probe_explicit_value_expr" in sc:
        ve = sc["probe_explicit_value_expr"]
        _check_must_share("probe_explicit_value_expr", ve, failures, require_probe_fired=True)
        cv = ve.get("captured_vars") or {}
        v32, v64 = cv.get("v32"), cv.get("v64")
        if v32 and v64:
            pat32 = re.compile(rf"\b{re.escape(v32)}\s*=\s*(.+)")
            pat64 = re.compile(rf"\b{re.escape(v64)}\s*=\s*(.+)")
            for b in ve["blocks"]:
                m32 = pat32.search(b["def_src"])
                m64 = pat64.search(b["def_src"])
                if not m32:
                    failures.append(f"probe_explicit_value_expr/{b['name']}: missing assignment for {v32}")
                elif "tl.int64" in m32.group(1) and "tl.int32" not in m32.group(1):
                    failures.append(f"probe_explicit_value_expr/{b['name']}: explicit int32 value_expr switched to int64: {m32.group(0)}")
                if not m64:
                    failures.append(f"probe_explicit_value_expr/{b['name']}: missing assignment for {v64}")
                elif "tl.int64" not in m64.group(1):
                    failures.append(f"probe_explicit_value_expr/{b['name']}: explicit int64 value_expr lost tl.int64: {m64.group(0)}")
        else:
            failures.append("probe_explicit_value_expr: missing captured variable names")

    # Group 5: WorkspaceArg outer_name isolation.
    if "probe_workspace_isolation" in sc:
        ws = sc["probe_workspace_isolation"]
        if not ws.get("injected"):
            failures.append("probe_workspace_isolation: failed to inject WorkspaceArg")
        else:
            _check_must_share("probe_workspace_isolation", ws, failures)
            _check_isolation(ws["defined_snapshots"], "probe_workspace_isolation", failures, require_ws=True)

    # Group 6: check_dtype static_assert emits each version's own dtype.
    if "probe_check_dtype_assert" in sc:
        cd = sc["probe_check_dtype_assert"]
        _check_must_share("probe_check_dtype_assert", cd, failures)
        var = (cd.get("captured_var") or {}).get("var")
        if not var:
            failures.append("probe_check_dtype_assert: missing captured variable")
        else:
            for b in cd["blocks"]:
                expected = "tl.int64" if b["is_i64"] else "tl.int32"
                want = f"tl.static_assert({var}.dtype == {expected})"
                if want not in b["def_src"]:
                    failures.append(f"probe_check_dtype_assert/{b['name']}: missing {want!r}")

    # Group 7: NullKernelHandler parity.
    if "null_kernel_handler" in sc:
        nh = sc["null_kernel_handler"]
        if nh.get("default_index_dtype") != "tl.int64":
            failures.append(f"null_kernel_handler: unexpected default index_dtype={nh.get('default_index_dtype')!r}")
        if "disable_reuse_dtype" in nh and nh["disable_reuse_dtype"] != "torch.int64":
            failures.append(f"null_kernel_handler: unexpected disable_reuse_dtype={nh['disable_reuse_dtype']!r}")
        if "as_torch_dtype" in nh and nh["as_torch_dtype"] != "torch.int64":
            failures.append(f"null_kernel_handler: unexpected as_torch_dtype={nh['as_torch_dtype']!r}")

    return len(failures) == 0, failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--agent-user", required=True)
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    reward_txt = log_dir / "reward.txt"
    reward = 0

    try:
        verifier_lib.sanitize_verifier_log_dir(log_dir)
        agent_uid = pwd.getpwnam(args.agent_user).pw_uid

        # #134: convergently kill all live non-exempt agent processes before snapshotting.
        reap = verifier_lib.terminate_agent_processes(agent_uid, max_rounds=10)
        print(f"[verifier] reaped agent processes: {reap}", flush=True)

        repo_dir = Path(args.repo)
        with tempfile.TemporaryDirectory(prefix="inductor-snap-") as snap_root:
            snap_dir = Path(snap_root) / "pytorch"
            try:
                # Upstream PyTorch tracks documentation symlinks (e.g. torch/_inductor/AGENTS.md);
                # strict=False still skips all symlinks/FIFOs/specials safely without following them.
                snap_info = verifier_lib.copy_tree_nofollow(repo_dir, snap_dir, strict=False)
                rejected = snap_info.get("rejected_entries") or []
                print(
                    f"[verifier] snapshot: files={snap_info['files_copied']} dirs={snap_info['dirs_created']} skipped={len(rejected)}",
                    flush=True,
                )
                for entry in rejected:
                    rel_path = entry.get("path", "")
                    if rel_path.endswith(".py") or entry.get("reason") not in ("symlink",):
                        raise ValueError(f"rejected unsafe candidate entry {rel_path!r}: {entry.get('reason')}")

                os_mod = __import__("os")
                os_mod.chmod(snap_root, 0o755)
                staged_worker = Path(snap_root) / "observe.py"
                shutil.copyfile(Path(__file__).resolve().parent / "observe.py", staged_worker)
                os_mod.chmod(staged_worker, 0o444)

                seed = secrets.randbelow(10_000) + 1
                result = verifier_lib.run_unprivileged_observation_worker(
                    staged_worker,
                    snap_dir,
                    {"seed": seed},
                    timeout_sec=300,
                    required_keys=("run_nonce", "scenarios", "errors"),
                )
                obs = result["observations"]
                passed, failures = _grade_observations(obs)
                if passed:
                    reward = 1
                    print("[verifier] PASS: all shared-body dual-index-dtype checks succeeded", flush=True)
                else:
                    reward = 0
                    print(f"[verifier] FAIL ({len(failures)} issues):", flush=True)
                    for line in failures:
                        print(f"  - {line}", flush=True)
            finally:
                if snap_dir.exists():
                    os_mod = __import__("os")
                    for root, dirs, _files in os_mod.walk(snap_dir, topdown=True):
                        try:
                            os_mod.chmod(root, 0o700)
                        except OSError:
                            pass
                        for d in dirs:
                            try:
                                os_mod.chmod(Path(root) / d, 0o700)
                            except OSError:
                                pass
    except Exception as exc:
        reward = 0
        print(f"[verifier] ERROR (fail-closed reward=0): {type(exc).__name__}: {exc}", flush=True)

    verifier_lib.write_reward_atomic(reward_txt, reward, also_write_json=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
