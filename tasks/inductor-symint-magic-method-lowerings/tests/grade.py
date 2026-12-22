"""Trusted root verifier for inductor-symint-magic-method-lowerings.

Terminates surviving agent processes, snapshots /workspace/pytorch via O_NOFOLLOW,
executes the unprivileged observation worker, and grades all behavioral contracts
and invariants in root before atomically writing binary 0/1 dual rewards.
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

    # Randomized inputs generated in trusted root to prevent hardcoded lookup cheating.
    payload = {
        "n_promote": secrets.choice([6, 8, 10]),
        "n_reg": secrets.choice([6, 8, 10]),
        "n_user": secrets.choice([6, 8, 10]),
        "n_base": secrets.choice([7, 8, 9]),
        "t_eq": secrets.choice([8, 9]),
        "n_guard": secrets.choice([7, 9, 11]),
        "t_guard": secrets.choice([9, 11, 13]),
        "operand_pairs": [
            [7, 9],
            [8, -7],
            [9, 4],
            [5, -3],
            [secrets.choice([6, 10, 12]), secrets.choice([5, 6, 7])],
        ],
        "ql_hint": secrets.choice([160, 192, 224]),
        "kl_hint": secrets.choice([96, 128]),
        "frame": secrets.choice([16, 32]),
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
            timeout_sec=480,
            required_keys=(
                "run_nonce",
                "sources",
                "custom_promote",
                "output_and_legacy",
                "registry_isolation",
                "user_lowerings",
                "magic_methods",
                "no_extra_guards",
                "symbolic_operands",
                "missing_meta_val",
                "subgraph_lowering",
            ),
            extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        obs = run["observations"]

    (log_dir / "observations.json").write_text(json.dumps(obs, indent=2), encoding="utf-8")

    # Verify all 3 candidate modules loaded strictly from the read-only snapshot.
    expected_sources = {
        "graph": str((snap_torch / "_inductor/graph.py").resolve()),
        "lowering": str((snap_torch / "_inductor/lowering.py").resolve()),
        "subgraph_lowering": str((snap_torch / "_inductor/subgraph_lowering.py").resolve()),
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

    sym_tags = {"SymInt", "SymFloat", "SymBool"}
    sympy_tags = {"sympy.Expr", "sympy.Basic"}

    def check() -> None:
        # 1. Custom op registered with symint_args=True receives SymInt and promotes properly.
        cp = require_group("custom_promote")
        assert cp["dtype_match"] is True, cp
        assert cp["out_dtype"] == "torch.int64", cp
        assert cp["equal"] is True, cp
        assert cp["num_calls"] == 1, cp
        assert cp["arg_types"] == ["SymInt"], cp

        # 2. Output SymTypes are converted back to sympy; default symint_args=False converts SymType inputs to sympy.
        ol = require_group("output_and_legacy")
        assert ol["ret_in_types"] == ["SymInt"], ol
        assert ol["ret_out_leaf_is_sympy_not_symtype"] is True, ol
        assert ol["legacy_received_types"] and all(t in sympy_tags for t in ol["legacy_received_types"]), ol
        assert ol["legacy_out_is_sympy_not_symtype"] is True, ol

        # 3. Registry isolation & re-registration revert.
        ri = require_group("registry_isolation")
        assert ri["after_opt_in"]["equal"] is True, ri
        assert ri["after_opt_in"]["types"] == ["SymInt"], ri
        assert ri["after_reregister_default"]["equal"] is True, ri
        assert ri["after_reregister_default"]["types"] and all(
            t in sympy_tags for t in ri["after_reregister_default"]["types"]
        ), ri
        assert ri["after_custom_dict_opt_in"]["equal"] is True, ri
        assert ri["after_custom_dict_opt_in"]["types"] and all(
            t in sympy_tags for t in ri["after_custom_dict_opt_in"]["types"]
        ), ri

        # 4. User lowerings receive sympy.Expr; returning None preserves SymInt for fallback built-in.
        ul = require_group("user_lowerings")
        assert ul["builtin_equal"] is True, ul
        assert ul["builtin_types"] == ["SymInt"], ul
        assert ul["user_equal"] is True, ul
        assert ul["user_types"] and all(t in sympy_tags for t in ul["user_types"]), ul
        assert ul["fallback_equal"] is True, ul
        assert ul["user_fallback_types"] and all(t in sympy_tags for t in ul["user_fallback_types"]), ul
        assert ul["builtin_after_fallback_types"] == ["SymInt"], ul

        # 5. All magic-method lowerings receive SymTypes and match eager outputs.
        mm = require_group("magic_methods")
        assert len(mm) >= 39, f"expected >= 39 magic methods, got {len(mm)}"
        failed_methods = {k: v for k, v in mm.items() if not v.get("ok") or not v.get("equal") or not v.get("saw_sym")}
        assert not failed_methods, f"magic method failures: {failed_methods}"

        # 6. Strict no-extra-guards invariant on backed and unbacked inputs.
        ng = require_group("no_extra_guards")
        for kind in ("backed", "unbacked"):
            entry = ng[kind]
            assert entry["equal"] is True, (kind, entry)
            assert len(entry["lowered"]) >= 1, (kind, entry)
            rec = entry["lowered"][0]
            assert rec["num_magic_ops"] > 0, (kind, rec)
            assert rec["new_guards"] == [], (kind, rec)
            assert rec["new_asserts"] == 0, (kind, rec)

        # 7. Backed, unbacked, and negative symbolic operands.
        so = require_group("symbolic_operands")
        for kind in ("backed", "unbacked", "negative"):
            assert so[kind]["equal_all"] is True, (kind, so[kind])

        # 8. Missing meta['val'] raises AssertionError mentioning SymType / meta['val'].
        mv = require_group("missing_meta_val")
        assert mv["raised"] is True, mv
        msg_l = mv["message"].lower()
        assert "symtype" in msg_l or "meta['val']" in msg_l or 'meta["val"]' in msg_l, mv

        # 9. Subgraph lowering passes SymInts when not overridden, sympy.Expr when overridden in additional_lowerings.
        sg = require_group("subgraph_lowering")
        assert sg["default_floordiv_types"] and any(
            t in sym_tags for call in sg["default_floordiv_types"] for t in call
        ), sg
        assert sg["default_rshift_types"] and any(
            t in sym_tags for call in sg["default_rshift_types"] for t in call
        ), sg
        assert sg["default_out_is_sympy_not_symtype"] is True, sg
        assert sg["default_out_vals"] == sg["expected_vals"], sg
        assert sg["sub_div_default_types"] and any(
            t in sym_tags for call in sg["sub_div_default_types"] for t in call
        ), sg
        assert sg["sub_div_default_vals"] == sg["expected_vals"], sg
        assert sg["additional_sub_div_types"] and all(
            call[0] in sympy_tags and all(t not in sym_tags for t in call)
            for call in sg["additional_sub_div_types"]
        ), sg
        assert sg["additional_rshift_types"] and any(
            t in sym_tags for call in sg["additional_rshift_types"] for t in call
        ), sg
        assert sg["additional_out_vals"] == sg["expected_vals"], sg

    try:
        check()
    except Exception:
        traceback.print_exc()
        raise SystemExit(0)
    else:
        print("All SymInt magic-method lowering contracts matched")
        write_reward_atomic(reward_path, 1)


if __name__ == "__main__":
    main()
