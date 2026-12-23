"""Trusted root verifier for inductor-slice-scatter-noop-reinplace.

Terminates surviving agent processes, snapshots /workspace/pytorch via O_NOFOLLOW,
executes the unprivileged observation worker, and grades all dual-bound
performance/IR and aliasing/mutation/symbolic soundness invariants in root before
atomically writing binary 0/1 reward.
"""

from __future__ import annotations

import json
from pathlib import Path
import pwd
import secrets
import shutil
import tempfile
import traceback

from verifier_lib import (
    copy_tree_nofollow,
    run_unprivileged_observation_worker,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)


def main() -> None:
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    terminate_agent_processes(pwd.getpwnam("agent").pw_uid)
    sanitize_verifier_log_dir(log_dir)
    reward_path = log_dir / "reward.txt"
    write_reward_atomic(reward_path, 0)

    # Randomized parameters generated in trusted root to prevent hardcoded cheating.
    seed = secrets.randbelow(1_000_000) + 1
    rows = 8 + secrets.randbelow(9)  # 8..16
    cols = 14 + 2 * secrets.randbelow(6)  # 14, 16, 18, 20, 22, 24
    start = 2 + secrets.randbelow(3)  # 2..4
    width = 3 + secrets.randbelow(4)  # 3..6
    end = start + width  # <= 10 < cols
    tail = 2 + secrets.randbelow(4)  # 2..5
    m = 12 + secrets.randbelow(9)  # 12..20
    w = 6 + secrets.randbelow(7)  # 6..12

    payload = {
        "seed": seed,
        "rows": rows,
        "cols": cols,
        "start": start,
        "end": end,
        "width": width,
        "tail": tail,
        "m": m,
        "w": w,
    }

    with tempfile.TemporaryDirectory(dir="/opt") as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        copy_tree_nofollow(Path("/workspace/pytorch"), root / "src")
        snap_torch = root / "src/torch"
        worker = root / "observe.py"
        shutil.copyfile("/tests/observe.py", worker)
        worker.chmod(0o444)

        run = run_unprivileged_observation_worker(
            worker,
            snap_torch,
            payload,
            timeout_sec=360,
            required_keys=(
                "run_nonce",
                "sources",
                "noop_perf",
                "noop_soundness",
                "mutated_base_compile",
                "reinplace_direct_fx",
            ),
            extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        obs = run["observations"]

    (log_dir / "observations.json").write_text(json.dumps(obs, indent=2), encoding="utf-8")

    # Verify both candidate modules loaded strictly from the read-only snapshot.
    expected_sources = {
        "post_grad": str((snap_torch / "_inductor/fx_passes/post_grad.py").resolve()),
        "reinplace": str((snap_torch / "_inductor/fx_passes/reinplace.py").resolve()),
    }
    for key, exp_path in expected_sources.items():
        actual_path = obs["sources"].get(key)
        if actual_path != exp_path:
            raise RuntimeError(
                f"candidate module {key!r} loaded from unexpected path: {actual_path!r} != {exp_path!r}"
            )

    def require_group(name: str) -> dict:
        group = obs[name]
        if not isinstance(group, dict) or not group.get("ok"):
            raise AssertionError(f"group {name} failed: {group}")
        return group["value"]

    def check() -> None:
        # 1. No-op self slice_scatter elimination & 2x count_numel reduction
        np_obs = require_group("noop_perf")
        opt_numel = np_obs["expected_numel"]
        for name in (
            "same_interior",
            "same_tail",
            "same_negative_tail",
            "same_negative_mixed_clamped",
            "same_oob_end",
            "same_neg_oob_start",
            "split_with_sizes_same",
        ):
            item = np_obs[name]
            assert item["has_after_post_grad"] is True, (name, item)
            assert item["scatter_count"] == 0, (name, item)
            assert item["numel"] == opt_numel, (name, item, opt_numel)
            assert item["max_abs_diff"] == 0.0, (name, item)

        # 2. No-op soundness: mismatched, step!=1, symbolic, hint-trap, 0-dim, alias/mutation
        ns = require_group("noop_soundness")
        unopt = ns["expected_unopt_numel"]
        unopt_even = ns["expected_unopt_numel_even"]

        diff = ns["diff_slice"]
        assert diff["scatter_count"] == 1, diff
        assert diff["numel"] == unopt, (diff, unopt)
        assert diff["max_abs_diff"] == 0.0, diff
        assert diff["diff_from_input"] > 0.0, diff

        s2 = ns["step2_same"]
        assert s2["scatter_count"] == 1, s2
        assert s2["numel"] == unopt_even, (s2, unopt_even)
        assert s2["max_abs_diff"] == 0.0, s2

        sm = ns["step_mismatch"]
        assert sm["scatter_count"] == 1, sm
        assert sm["numel"] == unopt_even, (sm, unopt_even)
        assert sm["max_abs_diff"] == 0.0, sm
        assert sm["diff_from_input"] > 0.0, sm

        sym = ns["symbolic_tail"]
        assert sym["has_after_post_grad"] is True, sym
        assert sym["scatter_count"] == 1, sym
        assert sym["diff1"] == 0.0 and sym["diff2"] == 0.0, sym

        trap = ns["symbolic_hint_trap"]
        assert trap["diff1"] == 0.0 and trap["diff2"] == 0.0, trap
        assert trap["diff_from_id2"] > 0.0, trap

        assert ns["zero_dim"]["max_abs_diff"] == 0.0, ns["zero_dim"]
        am = ns["alias_mutation"]
        assert am["max_abs_diff"] == 0.0, am
        assert am["aliases_input"] is False, am

        # 3. End-to-end torch.compile CPU with enable_auto_functionalized_v2=True
        mb = require_group("mutated_base_compile")
        for name in ("base_scatter", "copy_back_scatter", "tail_copy_back_scatter"):
            item = mb[name]
            assert item["has_after_post_grad"] is True, (name, item)
            assert item["scatter_count"] == 0, (name, item)
            assert item["max_abs_diff"] <= 1e-5, (name, item)

        bwd = mb["autograd_bwd"]
        assert bwd["has_after_post_grad"] is True, bwd
        assert bwd["scatter_count"] == 0, bwd
        assert bwd["grad_diff"] <= 1e-6, bwd

        for writes in ("one_op", "two_ops", "index_put_then_op"):
            item = mb["mutated_graph_input"][writes]
            assert item["has_after_post_grad"] is True, (writes, item)
            assert item["scatter_count"] == 1, (writes, item)
            assert item["s_diff"] == 0.0, (writes, item)
            assert item["x_diff"] == 0.0, (writes, item)
            assert item["aliases_x"] is False, (writes, item)

        # 4. Direct FX checks across rewiring & non-rewiring auto_functionalized_v2 forms
        fx_obs = require_group("reinplace_direct_fx")
        for fname in ("empty", "empty_strided", "new_empty_strided", "full"):
            item = fx_obs["fresh_factories"][fname]
            assert item == {"scatters": 0, "copies": 1}, (fname, item)

        nr = fx_obs["nonrewiring"]
        for pos_name in ("fresh_chain2", "fresh_view"):
            assert nr[pos_name] == {"scatters": 0, "copies": 1}, (pos_name, nr[pos_name])
        for neg_name in (
            "input_chain2",
            "input_single",
            "input_view",
            "op_return_value",
            "consumer_of_base",
        ):
            assert nr[neg_name] == {"scatters": 1, "copies": 0}, (neg_name, nr[neg_name])

        rw = fx_obs["rewiring"]
        assert rw == {
            "meta_absent": False,
            "cloned_0": False,
            "inplaced_empty": True,
            "input_view_inplaced_empty": False,
            "v1_fresh_inplaced_empty": False,
        }, rw

    try:
        check()
    except Exception:
        traceback.print_exc()
        raise SystemExit(0)
    else:
        print("All slice_scatter no-op and auto_functionalized_v2 reinplace checks passed")
        write_reward_atomic(reward_path, 1)


if __name__ == "__main__":
    main()
