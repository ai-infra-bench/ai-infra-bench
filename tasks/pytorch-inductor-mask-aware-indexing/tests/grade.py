"""Trusted root verifier for pytorch-inductor-mask-aware-indexing.

Terminates surviving agent processes, snapshots /workspace/pytorch via O_NOFOLLOW,
executes the unprivileged observation worker, and grades all behavioral contracts
and soundness invariants in root before atomically writing binary 0/1 reward.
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

    # Randomized parameters generated in trusted root to prevent hardcoded lookup cheating.
    stride = secrets.choice([32, 64, 128])
    r_range = secrets.choice([512, 1024, 2048])
    loop_bound = secrets.choice([64, 68, 72])
    group_bound = secrets.choice([416, 1024, 1447])
    # Keep xnumel strictly above 4 * max(const_div) == 128 so ModularIndexing(x, const_div, 4)
    # cannot simplify without the mask axiom.
    xnumel = 132 + secrets.randbelow(124)
    const_div = secrets.choice([8, 16, 32])

    payload = {
        "stride": stride,
        "r_range": r_range,
        "loop_bound": loop_bound,
        "group_bound": group_bound,
        "xnumel": xnumel,
        "const_div": const_div,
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
            timeout_sec=240,
            required_keys=(
                "run_nonce",
                "sources",
                "config_flag",
                "sizevars_axioms",
                "sizevars_cache",
                "triton_loads",
            ),
            extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        obs = run["observations"]

    (log_dir / "observations.json").write_text(json.dumps(obs, indent=2), encoding="utf-8")

    # Verify all 3 candidate modules executed from the read-only snapshot.
    expected_sources = {
        "config": str((snap_torch / "_inductor/config.py").resolve()),
        "sizevars": str((snap_torch / "_inductor/sizevars.py").resolve()),
        "triton": str((snap_torch / "_inductor/codegen/triton.py").resolve()),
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
        # 1. Default-off config flag
        cfg = require_group("config_flag")
        assert cfg == {
            "default_is_bool": True,
            "default_val": False,
            "patched_true": True,
            "restored_val": False,
        }, cfg

        # 2. SizeVarAllocator lane-local axioms
        sv = require_group("sizevars_axioms")
        for key, val in sv.items():
            assert val is True, f"sizevars_axioms[{key!r}] expected True, got {val!r}"

        # 3. SizeVarAllocator memoization cache isolation and reuse
        sc = require_group("sizevars_cache")
        for key, val in sc.items():
            assert val is True, f"sizevars_cache[{key!r}] expected True, got {val!r}"

        # 4. End-to-end TritonKernel.load generated Triton IR assertions
        tl = require_group("triton_loads")

        def assert_mod_removed(name: str) -> None:
            line = tl[name]
            assert "tl.load(" in line, (name, line)
            assert "%" not in line, f"{name}: expected '%' eliminated, got {line!r}"

        def assert_mod_kept(name: str) -> None:
            line = tl[name]
            assert "tl.load(" in line, (name, line)
            assert "%" in line, f"{name}: expected '%' preserved, got {line!r}"

        # Flag off preserves '%'
        assert_mod_kept("flag_off_lt")

        # Valid predicates and conjunctions eliminate '%'
        for op in ("lt", "le", "gt", "ge", "and_", "logical_and"):
            assert_mod_removed(f"op_{op}")

        # Unproven, trivial, contradictory, non-integer, lossy, and negative predicates keep '%'
        for name in (
            "op_unrelated",
            "op_always_false",
            "op_always_true",
            "op_bool_bound",
            "op_non_int_bound",
            "op_conj_false",
            "float_cast_rejected",
            "neg_base_rejected",
        ):
            assert_mod_kept(name)

        # Quotient modular indexing
        assert_mod_kept("quotient_flag_off")
        assert_mod_removed("quotient_flag_on")
        assert "//" not in tl["quotient_flag_on"], tl["quotient_flag_on"]

        # Precomputed-size replacement restoration (red/green split-reduction case)
        assert_mod_kept("precomp_flag_off")
        assert_mod_removed("precomp_flag_on")

        # Lossless vs lossy int64 -> int32 narrowing using kernel iteration ranges
        assert_mod_removed("narrow_in_range")
        assert_mod_removed("narrow_boundary_ok")
        assert_mod_kept("narrow_boundary_overflow")
        assert_mod_kept("narrow_out_of_range")

        # Mask-derived constant address guard must keep masked address (never unmasked + (0))
        const_line = tl["const_addr_guarded"]
        assert "tl.load(" in const_line, const_line
        assert "%" in const_line, f"const_addr_guarded collapsed address: {const_line!r}"
        assert "other=" in const_line or "," in const_line, (
            f"const_addr_guarded dropped mask/other: {const_line!r}"
        )

    try:
        check()
    except Exception:
        traceback.print_exc()
        raise SystemExit(0)
    else:
        print("All mask-aware index simplification observations matched")
        write_reward_atomic(reward_path, 1)


if __name__ == "__main__":
    main()
