#!/usr/bin/env python3
"""Trusted root-parent verifier for helion-triton-argreduce-max-min-narrow-index.

Never imports candidate Helion code. Safely snapshots /workspace/helion/helion
into a root-owned read-only directory, runs worker.py as uid=65534 with a
randomized seed, and grades all behavioral Triton CPU-interpreter + TTGIR
compilation observations strictly here in the trusted root parent.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib


def _grade(obs: dict[str, Any]) -> list[str]:
    failures: list[str] = []

    for name, val in sorted(obs.items()):
        if isinstance(val, dict) and "_error" in val:
            failures.append(
                f"{name}: worker error: {val['_error']}\n{val.get('_traceback', '')}"
            )
    if failures:
        return failures

    # 1. Interpreted argreduce (bf16 negative/partial-tile + rolled NaN across dtypes)
    ar = obs.get("argreduce_bf16_and_nan") or {}
    if not ar:
        failures.append("argreduce_bf16_and_nan: missing results")
    for k, v in sorted(ar.items()):
        if not (v.get("max_ok") is True and v.get("min_ok") is True):
            failures.append(f"argreduce_bf16_and_nan[{k}]: {v}")

    # 2. Name shadowing safety (helion_triton_helpers / triton_helpers parameters)
    sh = obs.get("argreduce_name_shadowing") or {}
    for tag in ("pers", "roll8"):
        v = sh.get(tag) or {}
        if not (
            v.get("max_ok") is True
            and v.get("min_ok") is True
            and v.get("ttgir_ok") is True
        ):
            failures.append(f"argreduce_name_shadowing[{tag}]: {v}")

    # 3. torch.max/min(x, dim) rows (persistent & rolled, bit-for-bit values + indices)
    mm = obs.get("max_min_dim_rows") or {}
    if not mm:
        failures.append("max_min_dim_rows: missing results")
    for k, v in sorted(mm.items()):
        if not (
            v.get("hv_ok") is True
            and v.get("hi_ok") is True
            and v.get("lv_ok") is True
            and v.get("li_ok") is True
            and v.get("ttgir_ok") is True
        ):
            failures.append(f"max_min_dim_rows[{k}]: {v}")

    # 4. torch.max/min variants (dim=0 cols, values-only, indices-only, discarded, 0-dim)
    mv = obs.get("max_min_dim_variants") or {}
    for tag in ("cols_pers", "cols_roll8"):
        v = mv.get(tag) or {}
        if not (v.get("v_ok") is True and v.get("i_ok") is True):
            failures.append(f"max_min_dim_variants[{tag}]: {v}")
    for flag in ("values_only_ok", "indices_only_ok", "discarded_ok", "scalar_0d_ok"):
        if mv.get(flag) is not True:
            failures.append(f"max_min_dim_variants[{flag}]: {mv.get(flag)}")

    # 5. Narrow index_dtype (int8/uint8/int16/uint16) looped & >127 table argmax
    ni = obs.get("narrow_index_argmax") or {}
    for dt in ("int8", "uint8", "int16", "uint16"):
        v = ni.get(f"looped_{dt}") or {}
        if not (
            v.get("max_ok") is True
            and v.get("min_ok") is True
            and v.get("ttgir_ok") is True
        ):
            failures.append(f"narrow_index_argmax[looped_{dt}]: {v}")
    for tag in ("pers", "roll32"):
        v = ni.get(f"table200_int8_{tag}") or {}
        if not (v.get("exact_ok") is True and v.get("ttgir_ok") is True):
            failures.append(f"narrow_index_argmax[table200_int8_{tag}]: {v}")

    # 6. Narrow index_dtype split reduction (4 x 512 table, 2 splits of 256 under int8)
    ns = obs.get("narrow_index_split_reduction") or {}
    if ns.get("close_ok") is not True:
        failures.append(f"narrow_index_split_reduction: {ns}")

    # 7. Large extent (>= 2**31) looped reduction TTGIR i64 stop soundness
    le = obs.get("large_extent_past_int32") or {}
    if not le:
        failures.append("large_extent_past_int32: missing results")
    for k, v in sorted(le.items()):
        if not (v.get("ttgir_ok") is True and v.get("loop_runs_to_stop") is True):
            failures.append(f"large_extent_past_int32[{k}]: {v}")

    # 8. Dynamic symbolic extent max/min runs and compiles
    dyn = obs.get("dynamic_symbolic_extent") or {}
    for dt in ("default", "uint32"):
        v = dyn.get(f"dynamic_max_min_{dt}") or {}
        if not (
            v.get("hv_ok") is True
            and v.get("hi_ok") is True
            and v.get("lv_ok") is True
            and v.get("li_ok") is True
            and v.get("ttgir_ok") is True
        ):
            failures.append(f"dynamic_symbolic_extent[dynamic_max_min_{dt}]: {v}")

    # 9. Normal int32 reductions regression check
    reg = obs.get("normal_reductions_regression") or {}
    for tag in ("pers", "roll16"):
        v = reg.get(tag) or {}
        if not (
            v.get("sum_ok") is True
            and v.get("amax_ok") is True
            and v.get("ttgir_ok") is True
        ):
            failures.append(f"normal_reductions_regression[{tag}]: {v}")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    repo = Path(args.repo)
    pkg_src = repo / "helion"
    if not pkg_src.is_dir():
        print(f"[verifier] FAIL: missing package directory {pkg_src}", file=sys.stderr)
        return 1

    snap_tmp = Path(tempfile.mkdtemp(prefix="helion-snap-", dir="/tmp"))
    try:
        os.chmod(snap_tmp, 0o755)
        verifier_lib.copy_tree_nofollow(pkg_src, snap_tmp / "helion", strict=True)
        os.chmod(snap_tmp, 0o555)

        params = {"seed": 100 + secrets.randbelow(50000)}
        run_res = verifier_lib.run_unprivileged_observation_worker(
            worker_script=Path(args.worker),
            candidate_snapshot_dir=snap_tmp,
            input_payload={"params": params},
            python_bin="/usr/local/bin/python3",
            timeout_sec=600,
            unpriv_uid=65534,
            unpriv_gid=65534,
            extra_env={
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            required_keys=("run_nonce", "observations"),
        )
        obs = run_res["observations"]["observations"]
        failures = _grade(obs)
        report = {
            "passed": len(failures) == 0,
            "failure_count": len(failures),
            "failures": failures,
            "observations": obs,
        }
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if failures:
            for item in failures:
                print(f"[verifier] FAIL: {item}", file=sys.stderr)
            return 1
        print(
            "[verifier] PASS: all argreduce, torch.max/min(dim), narrow-index, and large-extent checks succeeded"
        )
        return 0
    except Exception as exc:
        print(f"[verifier] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        for root_d, dirs, files in os.walk(snap_tmp, topdown=True):
            try:
                os.chmod(root_d, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root_d) / d, 0o700)
                except OSError:
                    pass
            for f in files:
                try:
                    os.chmod(Path(root_d) / f, 0o600)
                except OSError:
                    pass
        shutil.rmtree(snap_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
