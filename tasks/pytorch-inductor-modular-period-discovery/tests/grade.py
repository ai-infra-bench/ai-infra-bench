"""Trusted root verifier for pytorch-inductor-modular-period-discovery.

Terminates surviving agent processes, snapshots /workspace/pytorch via O_NOFOLLOW,
executes the unprivileged observation worker, and grades all behavioral contracts
in root before atomically writing binary 0/1 reward.txt + reward.json.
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
    s_hi = 11 + secrets.randbelow(19)
    s_mid = 3 + secrets.randbelow(7)
    s_lo = 1 + secrets.randbelow(5)
    heads = secrets.choice([2, 4])
    head_dim = secrets.choice([32, 64])
    batch = secrets.choice([16, 32, 64])
    base_off = 64 * (1 + secrets.randbelow(8))
    sym_a = 5 + secrets.randbelow(11)
    sym_b = 2 + secrets.randbelow(5)
    sym_k = 4 + secrets.randbelow(5)
    triton_offset = 16 * (1 + secrets.randbelow(8))

    payload = {
        "s_hi": s_hi,
        "s_mid": s_mid,
        "s_lo": s_lo,
        "heads": heads,
        "head_dim": head_dim,
        "batch": batch,
        "base_off": base_off,
        "sym_a": sym_a,
        "sym_b": sym_b,
        "sym_k": sym_k,
        "triton_offset": triton_offset,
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
                "hierarchical",
                "coupled",
                "composed",
                "residuals",
                "symbolic_and_guards",
                "simd_tiling",
                "triton_block_ptr",
            ),
            extra_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        obs = run["observations"]

    (log_dir / "observations.json").write_text(json.dumps(obs, indent=2), encoding="utf-8")

    # Verify all 4 candidate modules executed from the read-only snapshot.
    expected_sources = {
        "block_analysis": str((snap_torch / "_inductor/codegen/block_analysis.py").resolve()),
        "simd": str((snap_torch / "_inductor/codegen/simd.py").resolve()),
        "triton": str((snap_torch / "_inductor/codegen/triton.py").resolve()),
        "sizevars": str((snap_torch / "_inductor/sizevars.py").resolve()),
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
        # 1. Hierarchical divisibility chains, negative strides, scaled mod, long chain
        h = require_group("hierarchical")
        c28 = h["chain_2_8"]
        assert c28["agrees"] is True
        assert c28["match"] == {
            "dims": {"x": ["4", "4", "2"]},
            "strides": {"x": [str(s_hi + 4 * s_mid), str(s_mid), str(s_lo)]},
            "offset": "0",
        }, c28

        neg = h["neg_3d"]
        assert neg["agrees"] is True
        assert neg["match"] == {
            "dims": {"x": ["2", "8", "8"]},
            "strides": {"x": [str(-s_hi), str(-s_mid), str(-s_lo)]},
            "offset": "0",
        }, neg

        sc = h["scaled_mod"]
        assert sc["agrees"] is True
        assert sc["match"] == {
            "dims": {"x": ["4", "2"]},
            "strides": {"x": ["0", "3"]},
            "offset": "0",
        }, sc

        rg = h["rank_gt_ops"]
        assert rg["agrees"] is True
        assert rg["match"] == {
            "dims": {"x": ["2", "8", "8"]},
            "strides": {"x": ["1", "1", "0"]},
            "offset": "0",
        }, rg

        ident = h["identity"]
        assert ident["agrees"] is True
        assert ident["match"] == {
            "dims": {"x": ["2", "4"]},
            "strides": {"x": ["4", "1"]},
            "offset": "0",
        }, ident

        lc = h["long_chain"]
        assert lc["agrees"] is True
        assert lc["match"]["offset"] == "0"
        assert lc["match"]["dims"]["x"] == ["2"] * 21
        assert lc["match"]["strides"]["x"] == [str(2**p - 1) for p in range(20, 0, -1)] + ["1"]

        # 2. Coupled QKV / SDPA coordinate periods
        cp = require_group("coupled")
        qkv_stride = 3 * heads * head_dim
        for with_indep in (False, True):
            for with_res in (False, True):
                item = cp[f"indep_{int(with_indep)}_res_{int(with_res)}"]
                assert item["agrees"] is True, item
                m = item["match"]
                exp_dims = {"z": [str(batch), str(heads)], "x": [str(head_dim)]}
                exp_strides = {
                    "z": [str(qkv_stride if with_indep else 0), str(head_dim)],
                    "x": ["1"],
                }
                if with_res:
                    exp_dims["seq"] = ["20"]
                    exp_strides["seq"] = ["0"]
                assert m["dims"] == exp_dims, (with_indep, with_res, m)
                assert m["strides"] == exp_strides, (with_indep, with_res, m)
                exp_off = f"seq**2 + {base_off}" if with_res else str(base_off)
                assert m["offset"] == exp_off, (with_indep, with_res, m)

        # 3. Composed periodic operations & integral-split guard
        comp = require_group("composed")
        expected_composed = {
            "fdiv_mod_2x": (["4", "4", "2"], ["0", "1", "0"]),
            "fdiv_sum": (["4", "2", "4"], ["1", "1", "0"]),
            "mod_2_mod": (["2", "4", "4"], ["0", "0", "2"]),
            "fdiv_mod_2_mod": (["2", "4", "2", "2"], ["0", "0", "1", "0"]),
            "symbolic_scale": (["4", "4", "2"], ["0", "scale", "1"]),
        }
        for name, (edims, estrides) in expected_composed.items():
            item = comp[name]
            assert item["agrees"] is True, name
            assert item["match"] == {
                "dims": {"x": edims},
                "strides": {"x": estrides},
                "offset": "0",
            }, (name, item)

        for div in (2, 4):
            item = comp[f"integral_div_{div}"]
            assert item["agrees"] is True
            assert item["match"] == {
                "dims": {"x": ["4", str(8 // div), str(div)]},
                "strides": {"x": ["0", "1", "0"]},
                "offset": "0",
            }, (div, item)
        item3 = comp["integral_div_3"]
        assert item3["match"]["dims"]["x"] == ["32"], item3
        assert item3["match"]["offset"] != "0", item3

        # 4. Residuals, partial splits, split-coordinate non-leakage, illegal splits
        res = require_group("residuals")
        assert res["non_affine_orth"]["agrees"] is True
        assert res["non_affine_orth"]["match"] == {
            "dims": {"x": ["4", "4"], "y": ["8"]},
            "strides": {"x": ["16", "1"], "y": ["0"]},
            "offset": "y**2",
        }, res["non_affine_orth"]

        assert res["periodic_orth"]["agrees"] is True
        assert res["periodic_orth"]["match"]["dims"] == {"x": ["4", "4"], "y": ["12"]}
        assert res["periodic_orth"]["match"]["strides"] == {"x": ["16", "1"], "y": ["0"]}
        assert res["periodic_orth"]["match"]["offset"] != "0"

        for tag in ("sin", "sq", "incompat"):
            u = res[f"unsup_{tag}"]
            assert u["match"]["dims"] == {"x": ["12"], "y": ["4", "4"]}, (tag, u)
            assert u["offset_diff_zero"] is True, (tag, u)

        for tag in ("incompat_plus_y2", "mul_axes"):
            nl = res[f"no_leak_{tag}"]
            assert nl is not None and nl["dims"] == {"x": ["12"], "y": ["8"]} and nl["offset"] != "0", (tag, nl)

        for tag, numel in (("shift_mod", 16), ("quad_mod", 16), ("nondiv_fdiv", 15)):
            ill = res[f"illegal_{tag}"]
            assert ill is not None and ill["dims"] == {"x": [str(numel)]} and ill["strides"] == {"x": ["0"]} and ill["offset"] != "0", (tag, ill)

        ca = res["complete_affine"]
        assert ca == {
            "dims": {"x": ["4", "4"], "y": ["4", "2"]},
            "strides": {"x": ["16", "1"], "y": ["3", "1"]},
            "offset": "0",
        }, ca

        # 5. Symbolic period, negative-base ModularIndexing, SizeVarAllocator negative divisor
        sg = require_group("symbolic_and_guards")
        assert sg["symbolic_period"] == {
            "dims": {"x": [str(sym_k), "p"]},
            "strides": {"x": [str(sym_a), str(sym_b)]},
            "offset": "0",
        }, sg["symbolic_period"]

        nb = sg["neg_base_mod"]
        assert nb["kept_unsplit"] is True and nb["offset_is_zero"] is False, nb
        nbc = sg["neg_base_concrete"]
        assert nbc["kept_unsplit"] is True and nbc["offset_is_zero"] is False, nbc

        sv = sg["sizevars_neg_div"]
        assert sv["val_at_1"] == sv["expected_at_1"] == -2, sv

        # 6. SIMDScheduling.get_nd_tilings
        st = require_group("simd_tiling")
        q_div = st[f"qkv_{batch * heads}"]
        assert q_div["compatible"] is True and q_div["dep_unchanged"] is True, q_div
        pw_div = [v for k, v in q_div["top"].items() if not k.startswith("r")]
        assert pw_div == [str(batch), str(heads), "20", str(head_dim)], q_div

        q_nondiv = st[f"qkv_{batch * heads + 1}"]
        assert q_nondiv["compatible"] is True and q_nondiv["dep_unchanged"] is True, q_nondiv
        pw_nondiv = [v for k, v in q_nondiv["top"].items() if not k.startswith("r")]
        assert pw_nondiv == [str(batch * heads + 1), "20", str(head_dim)], q_nondiv

        assert st["unsup_partial"] == {"contains_expected": True, "dep_unchanged": True}
        assert st["residual_red_0"] == {"contains_expected": True, "dep_unchanged": True}
        assert st["residual_red_1"] == {"contains_expected": True, "dep_unchanged": True}

        # 7. TritonKernel.indexing(..., block_ptr=True) & BlockParameters offset
        tb = require_group("triton_block_ptr")
        assert tb["const_residual"] == {
            "is_block_ptr": True,
            "shape": ["4", "4"],
            "strides": ["128", "16"],
            "constant_offset": str(triton_offset + 8),
        }, tb["const_residual"]
        assert tb["nonconst_rejected"] == {"is_block_ptr": False}, tb["nonconst_rejected"]
        assert tb["bp_offset"] == {
            "sum": str(triton_offset + 8),
            "sorted": str(triton_offset + 8),
            "filtered": str(triton_offset + 8),
        }, tb["bp_offset"]

    try:
        check()
    except Exception:
        traceback.print_exc()
        raise SystemExit(0)
    else:
        print("All modular period discovery observations matched")
        write_reward_atomic(reward_path, 1)


if __name__ == "__main__":
    main()
