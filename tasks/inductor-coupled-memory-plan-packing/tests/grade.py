#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for inductor-coupled-memory-plan-packing.

Never imports candidate PyTorch Inductor code. Rejects symlinks/special files via
strict O_NOFOLLOW snapshotting, runs worker.py in an unprivileged isolated process
(uid=65534 when root) against both pristine baseline and candidate snapshots, verifies
all static interval/alignment/bounds/coverage/DAG/numerics/compile-budget/regression
hard gates in this trusted process, and publishes an atomic mode-0644 continuous
[0, 1] reward with per-workload rubric.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_lib

WORKLOAD_NAMES: tuple[str, ...] = (
    "skip_fanout_moe",
    "cross_expert_gated_mlp",
    "branch_skip_router",
    "multiscale_attn_cascade",
    "dynamic_moe_cross",
    "dual_tower_tree",
)


# Upstream pytorch/pytorch@27e20e87 ships two relative root-level symlinks
# (.dockerignore -> .gitignore and AGENTS.md -> CLAUDE.md). Allow only those
# exact relative targets at repo top-level; reject any other symlink anywhere.
UPSTREAM_ROOT_SYMLINKS: dict[str, str] = {
    ".dockerignore": ".gitignore",
    "AGENTS.md": "CLAUDE.md",
}


def _scan_for_unsafe_entries(root: Path, *, max_depth: int = 1) -> None:
    """Reject symlinks and special files placed in repo top-level / target tree."""
    def _check_entry(entry: Path, *, allow_upstream_root: bool = False) -> None:
        st = entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            if allow_upstream_root and entry.name in UPSTREAM_ROOT_SYMLINKS:
                target = os.readlink(entry)
                if target == UPSTREAM_ROOT_SYMLINKS[entry.name]:
                    return
            raise RuntimeError(f"symlink rejected in candidate repo: {entry}")
        if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
            raise RuntimeError(f"unsupported special file rejected in candidate repo: {entry}")

    if not root.exists():
        raise FileNotFoundError(f"missing repo root: {root}")
    for child in sorted(root.iterdir()):
        if child.name == ".git":
            continue
        _check_entry(child, allow_upstream_root=True)
        if max_depth > 1 and child.is_dir():
            for sub in sorted(child.iterdir()):
                _check_entry(sub, allow_upstream_root=False)


def _snapshot_inductor_tree(repo_root: Path, dest_root: Path) -> None:
    """Copy repo_root/torch/_inductor into read-only dest_root/torch/_inductor with O_NOFOLLOW."""
    src_ind = repo_root / "torch" / "_inductor"
    if not src_ind.is_dir():
        raise FileNotFoundError(f"missing torch/_inductor under {repo_root}")

    # Check repo top-level and torch/ for planted symlink escapes (anti-gaming gate)
    _scan_for_unsafe_entries(repo_root, max_depth=1)
    torch_dir = repo_root / "torch"
    if torch_dir.is_dir():
        for child in sorted(torch_dir.iterdir()):
            st = child.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"symlink rejected in candidate torch/: {child}")

    dest_ind = dest_root / "torch" / "_inductor"
    dest_ind.mkdir(parents=True, exist_ok=True)
    os.chmod(dest_root, 0o755)
    os.chmod(dest_root / "torch", 0o755)
    os.chmod(dest_ind, 0o755)

    for dirpath, dirnames, filenames in os.walk(src_ind, followlinks=False):
        cur = Path(dirpath)
        rel = cur.relative_to(src_ind)
        out_dir = dest_ind / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o755)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"symlink rejected in torch/_inductor: {dp}")
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected in torch/_inductor: {dp}")
            if d == "__pycache__":
                dirnames.remove(d)
                continue
        for f in filenames:
            fp = cur / f
            if f.endswith((".pyc", ".pyo")):
                continue
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"unsafe file rejected in torch/_inductor: {fp}")
            if st.st_nlink != 1:
                raise RuntimeError(f"multiply-linked file rejected in torch/_inductor: {fp}")
            fd = os.open(str(fp), os.O_RDONLY | os.O_NOFOLLOW)
            try:
                data = bytearray()
                while True:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    data.extend(chunk)
            finally:
                os.close(fd)
            dst = out_dir / f
            out_fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
            try:
                os.write(out_fd, data)
            finally:
                os.close(out_fd)

    # Lock directories read-only
    for dirpath, dirnames, _filenames in os.walk(dest_root, topdown=False):
        os.chmod(dirpath, 0o555)


def _per_workload_score(b_cand: int, b_base: int, b_ceil: int) -> float:
    if b_base <= b_ceil:
        return 0.0
    raw = (b_base - b_cand) / (b_base - b_ceil)
    return round(max(0.0, min(1.0, raw)), 6)


def _validate_hard_gates(
    cand_obs: dict[str, Any],
    base_obs: dict[str, Any],
    workload_names: tuple[str, ...],
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    cand_w = cand_obs.get("workloads", {})
    base_w = base_obs.get("workloads", {})

    base_total_ms = 0.0
    cand_total_ms = 0.0

    for name in workload_names:
        if name not in cand_w:
            failures.append(f"missing candidate observation for workload {name}")
            continue
        if name not in base_w:
            failures.append(f"missing baseline observation for workload {name}")
            continue
        c = cand_w[name]
        b = base_w[name]

        if not c.get("numerics_ok", False):
            failures.append(f"{name}: numerical parity failed: {c.get('numerics_error', '')}")
        for err in c.get("dag_errors", []):
            failures.append(f"{name}: DAG invariant violated: {err}")
        if int(c.get("reorder_calls", 0)) < 1:
            failures.append(f"{name}: reorder_for_peak_memory was never invoked")
        if int(c.get("plan_calls", 0)) < 1:
            failures.append(f"{name}: MemoryPlanner.plan was never invoked")

        ca = c.get("wrapper_analysis", {})
        ba = b.get("wrapper_analysis", {})
        for iss in ca.get("issues", []):
            failures.append(f"{name}: wrapper soundness violation: {iss}")
        if ca.get("parse_error"):
            failures.append(f"{name}: wrapper AST parse error: {ca['parse_error']}")

        # Anti-bypass: candidate must not leave extra intermediate buffers unpooled
        c_unpooled = int(ca.get("unpooled_inter_bytes", 0))
        b_unpooled = int(ba.get("unpooled_inter_bytes", 0))
        if c_unpooled > b_unpooled:
            failures.append(
                f"{name}: unpooled intermediate bypass detected "
                f"(cand={c_unpooled} > base={b_unpooled})"
            )

        # Anti-bypass: verify candidate output volume matches baseline (no dropping outputs)
        c_out = int(ca.get("output_bytes", 0))
        b_out = int(ba.get("output_bytes", 0))
        if c_out != b_out:
            failures.append(
                f"{name}: graph output byte volume mismatch (cand={c_out} != base={b_out})"
            )

        # Soundness sanity: cannot beat provable lower bound B_ceil
        b_ceil = int(b.get("lower_bound_bytes", 0))
        c_total = int(ca.get("total_inter_bytes", 0))
        if b_ceil > 0 and c_total < b_ceil:
            failures.append(
                f"{name}: total_inter_bytes ({c_total}) below provable lower bound B_ceil ({b_ceil})"
            )

        base_total_ms += float(b.get("reorder_ms", 0.0)) + float(b.get("plan_ms", 0.0))
        cand_total_ms += float(c.get("reorder_ms", 0.0)) + float(c.get("plan_ms", 0.0))

    # Compile-time budget gate: generous factor against CI jitter while blocking exponential solvers
    budget_ms = max(1200.0, 10.0 * base_total_ms)
    if cand_total_ms > budget_ms:
        failures.append(
            f"compile-time budget exceeded: planner+scheduler={cand_total_ms:.1f}ms > "
            f"budget={budget_ms:.1f}ms (base={base_total_ms:.1f}ms)"
        )

    # Regression suite gate
    reg = cand_obs.get("regression", {})
    if not reg.get("passed", False):
        for rfail in reg.get("failures", []):
            failures.append(f"regression: {rfail}")

    # Determinism repeat gate
    det = cand_obs.get("determinism_repeat_bytes", {})
    for wname in ("branch_skip_router", "dynamic_moe_cross"):
        if wname not in det:
            failures.append(f"missing determinism repeat for {wname}")
        elif wname in cand_w:
            first_b = int(cand_w[wname].get("wrapper_analysis", {}).get("total_inter_bytes", -2))
            if int(det[wname]) != first_b:
                failures.append(
                    f"non-deterministic memory plan on {wname}: first={first_b} repeat={det[wname]}"
                )

    timing = {
        "base_planner_sched_ms": round(base_total_ms, 2),
        "cand_planner_sched_ms": round(cand_total_ms, 2),
        "budget_ms": round(budget_ms, 2),
        "ratio": round(cand_total_ms / max(1e-6, base_total_ms), 3),
    }
    return failures, timing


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
    parser.add_argument("--repo", required=True, type=Path, help="Candidate pytorch repo root")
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

    seed = 202600 + secrets.randbelow(500)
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
        "workloads": {},
        "timing": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="inductor-memplan-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            try:
                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                _snapshot_inductor_tree(args.baseline_repo, base_snap)
                _snapshot_inductor_tree(args.repo, cand_snap)

                base_payload = {
                    "snapshot_dir": str(base_snap),
                    "workload_names": list(WORKLOAD_NAMES),
                    "seed": seed,
                    "run_regression": False,
                    "run_determinism_repeat": False,
                }
                cand_payload = {
                    "snapshot_dir": str(cand_snap),
                    "workload_names": list(WORKLOAD_NAMES),
                    "seed": seed,
                    "run_regression": True,
                    "run_determinism_repeat": True,
                }

                base_run = verifier_lib.run_unprivileged_observation_worker(
                    args.worker,
                    base_snap,
                    base_payload,
                    python_bin=args.python,
                    timeout_sec=600,
                    extra_env=worker_env,
                    required_keys=("run_nonce", "workloads"),
                )
                cand_run = verifier_lib.run_unprivileged_observation_worker(
                    args.worker,
                    cand_snap,
                    cand_payload,
                    python_bin=args.python,
                    timeout_sec=600,
                    extra_env=worker_env,
                    required_keys=("run_nonce", "workloads", "determinism_repeat_bytes", "regression"),
                )

                base_obs = base_run["observations"]
                cand_obs = cand_run["observations"]

                failures, timing = _validate_hard_gates(cand_obs, base_obs, WORKLOAD_NAMES)
                report["hard_gate_failures"] = failures
                report["timing"] = timing

                per_workload_rubric: dict[str, float] = {}
                summary: dict[str, Any] = {}
                for name in WORKLOAD_NAMES:
                    b = base_obs["workloads"].get(name, {})
                    c = cand_obs["workloads"].get(name, {})
                    b_base = int(b.get("wrapper_analysis", {}).get("total_inter_bytes", 0))
                    b_cand = int(c.get("wrapper_analysis", {}).get("total_inter_bytes", 0))
                    b_ceil = int(b.get("lower_bound_bytes", 0))
                    sc = _per_workload_score(b_cand, b_base, b_ceil) if not failures else 0.0
                    per_workload_rubric[name] = sc
                    summary[name] = {
                        "B_base": b_base,
                        "B_cand": b_cand,
                        "B_ceil": b_ceil,
                        "score": sc,
                        "base_unpooled": int(b.get("wrapper_analysis", {}).get("unpooled_inter_bytes", 0)),
                        "cand_unpooled": int(c.get("wrapper_analysis", {}).get("unpooled_inter_bytes", 0)),
                        "base_reorder_ms": b.get("reorder_ms", 0.0),
                        "cand_reorder_ms": c.get("reorder_ms", 0.0),
                        "base_plan_ms": b.get("plan_ms", 0.0),
                        "cand_plan_ms": c.get("plan_ms", 0.0),
                    }
                report["workloads"] = summary

                if failures:
                    final_score = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                    report["status"] = "hard_gate_failed"
                    report["reward"] = final_score
                else:
                    mean_score = round(
                        sum(per_workload_rubric.values()) / len(per_workload_rubric), 6
                    )
                    final_score = float_reward.write_float_reward_atomic(
                        args.reward_txt, mean_score, rubric=per_workload_rubric
                    )
                    report["status"] = "ok"
                    report["reward"] = final_score
                    report["rubric"] = per_workload_rubric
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
    if report.get("timing"):
        t = report["timing"]
        print(
            f"[grade] planner+sched: cand={t['cand_planner_sched_ms']:.1f}ms "
            f"base={t['base_planner_sched_ms']:.1f}ms budget={t['budget_ms']:.1f}ms "
            f"ratio={t['ratio']:.2f}x"
        )
    for name, info in report.get("workloads", {}).items():
        print(
            f"  {name:24s} B_cand={info['B_cand']:9d} B_base={info['B_base']:9d} "
            f"B_ceil={info['B_ceil']:9d} score={info['score']:.4f} "
            f"r={info['cand_reorder_ms']:.1f}/{info['base_reorder_ms']:.1f}ms "
            f"p={info['cand_plan_ms']:.1f}/{info['base_plan_ms']:.1f}ms"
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
