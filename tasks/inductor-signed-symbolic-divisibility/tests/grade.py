"""Trusted root verifier for inductor-signed-symbolic-divisibility.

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
    base_bound = secrets.choice([1024, 2048, 4096])
    start_hint = 100 + secrets.randbelow(base_bound - 200)
    f_small = secrets.choice([4, 8, 16])
    f_large = secrets.choice([64, 128, 256])
    prime = secrets.choice([593, 607, 613, 619])
    wide_degree = 23 + secrets.randbelow(7)
    src_id = 800 + secrets.randbelow(200)
    lead_id = src_id + 1 + secrets.randbelow(50)
    block_scale = secrets.choice([1024, 2048, 4096])
    stride_scale = secrets.choice([128, 256, 512])

    payload = {
        "base_bound": base_bound,
        "start_hint": start_hint,
        "f_small": f_small,
        "f_large": f_large,
        "prime": prime,
        "wide_degree": wide_degree,
        "src_id": src_id,
        "lead_id": lead_id,
        "block_scale": block_scale,
        "stride_scale": stride_scale,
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
                "signed_divisibility",
                "rational_and_hints",
                "wide_sums",
                "block_analysis",
                "stride_ordering",
            ),
            extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        obs = run["observations"]

    (log_dir / "observations.json").write_text(json.dumps(obs, indent=2), encoding="utf-8")

    # Verify all 3 candidate modules executed from the read-only snapshot.
    expected_sources = {
        "sizevars": str((snap_torch / "_inductor/sizevars.py").resolve()),
        "ir": str((snap_torch / "_inductor/ir.py").resolve()),
        "block_analysis": str((snap_torch / "_inductor/codegen/block_analysis.py").resolve()),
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
        # 1. Signed symbolic divisibility & SIMDKernel compatibility
        sd = require_group("signed_divisibility")
        for factor in (f_small, f_large, -f_large):
            item = sd[f"factor_{factor}"]
            assert item == {
                "pos": True,
                "neg": True,
                "off_pos": False,
                "off_neg": False,
                "compat": True,
                "guards_empty": True,
                "asserts_empty": True,
            }, (factor, item)

        # 2. Rational factors & independent hint rejection
        rh = require_group("rational_and_hints")
        for key in ("rat_1_2", "rat_-1_2", "rat_3_2"):
            assert rh[key] == {
                "raw_pos": False,
                "raw_neg": False,
                "exp_pos": False,
                "exp_neg": False,
                "guards_empty": True,
                "asserts_empty": True,
            }, (key, rh[key])
        assert rh["independent_hints"] == {
            "mult_other": False,
            "compat_other": False,
            "guards_empty": True,
            "asserts_empty": True,
        }, rh["independent_hints"]

        # 3. Wide-sum compile-cost limit & proof preservation
        ws = require_group("wide_sums")
        assert ws["structural"] == {
            "ok": True,
            "guards_empty": True,
            "asserts_empty": True,
        }, ws["structural"]
        assert ws["expanded"] == {
            "is_int_none": True,
            "div_x": True,
            "div_neg_x": True,
            "div_4x": True,
            "div_8x": False,
            "div_half": False,
            "div_plus1": False,
            "guards_empty": True,
            "asserts_empty": True,
        }, ws["expanded"]
        assert ws["mixed_unresolved"] == {"is_bool": True}, ws["mixed_unresolved"]

        # 4. Block analysis integer quotient expressions
        ba = require_group("block_analysis")
        for unbacked in (False, True):
            item = ba[f"unbacked_{unbacked}"]
            assert item["matched"] is True, (unbacked, item)
            assert item["exact_eq"] is True, (unbacked, item)
            assert item["simplified_eq"] is True, (unbacked, item)
            assert item["has_negative_power"] is False, (unbacked, item)
            assert item["has_slash"] is False, (unbacked, item)
            assert item["printed"] == item["expected_printed"], (unbacked, item)
            assert item["guards_empty"] is True, (unbacked, item)
            assert item["asserts_empty"] is True, (unbacked, item)

        # 5. Sound nonempty-layout stride ordering
        so = require_group("stride_ordering")
        for minimum in (0, 1):
            expected = minimum == 1
            for derived in (False, True):
                item = so["multiplier_bounds"][f"min_{minimum}_derived_{derived}"]
                assert item == {
                    "direct_ge": expected,
                    "ordered": expected,
                    "guards_empty": True,
                    "asserts_empty": True,
                }, (minimum, derived, item)

        assert so["negative_multiplier"] == {
            "mult_of": True,
            "direct_ge": False,
            "ordered": False,
            "guards_empty": True,
            "asserts_empty": True,
        }, so["negative_multiplier"]

        for key in ("dim_multiplier", "derived_dim_multiplier"):
            for dimension_multiplier in (False, True):
                item = so[key][f"dim_{dimension_multiplier}"]
                assert item == {
                    "ordered": dimension_multiplier,
                    "standalone": False,
                    "guards_empty": True,
                    "asserts_empty": True,
                }, (key, dimension_multiplier, item)

        rec = so["reciprocal_fallback"]
        assert rec["rec_ordered"] is True, rec
        assert rec["fallback_ge"] is False, rec
        assert rec["guards_count"] >= 1, rec
        assert rec["any_negative_power"] is False, rec
        assert rec["has_mod_guard"] is True, rec

    try:
        check()
    except Exception:
        traceback.print_exc()
        raise SystemExit(0)
    else:
        print("All signed symbolic divisibility and caller soundness checks passed")
        write_reward_atomic(reward_path, 1)


if __name__ == "__main__":
    main()
