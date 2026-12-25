#!/usr/bin/env python3
"""Trusted root grader for torchtitan-dp-global-balancer.

NEVER imports candidate code or torch. Snapshots candidate files safely via
verifier_lib.copy_tree_nofollow, runs worker.py unprivileged (uid=65534), and
independently computes all optimality, conservation, locality, CP-agreement,
resumability, deadlock-freedom, shutdown, and wiring checks.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import pwd
import secrets
import socket
import struct
import sys
import tempfile
from typing import Any

sys.path.insert(0, "/tests")
import verifier_lib


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _expected_row_digests(dp_rank: int, idx: int, seed: int) -> dict[str, Any]:
    n_pix = (idx + 1) * 3
    pix_vals = [float((seed + 131 * dp_rank + 17 * idx + j) % 997) / 16.0 for j in range(n_pix)]
    pix_bytes = struct.pack(f"<{n_pix}f", *pix_vals)
    pix_digest = hashlib.sha256(
        f"torch.float32:({idx + 1}, 3):".encode("utf-8") + pix_bytes
    ).hexdigest()

    n_mask = idx + 2
    mask_bytes = bytes(1 if ((seed + dp_rank + idx + j) % 2 == 0) else 0 for j in range(n_mask))
    mask_digest = hashlib.sha256(
        f"torch.bool:({n_mask},):".encode("utf-8") + mask_bytes
    ).hexdigest()

    n_w = 2 * (idx + 1)
    w_vals = [int(seed * 7 + dp_rank * 1009 + idx * 37 + j) for j in range(n_w)]
    w_bytes = struct.pack(f"<{n_w}q", *w_vals)
    w_digest = hashlib.sha256(
        f"torch.int64:(2, {idx + 1}):".encode("utf-8") + w_bytes
    ).hexdigest()

    return {
        "pixels_digest": pix_digest,
        "mask_digest": mask_digest,
        "nested_meta": [dp_rank, idx],
        "nested_weights_digest": w_digest,
    }


def _expected_blob_digest(size: int, byte_seed: int) -> str:
    chunk = bytes(((byte_seed + i * 31) & 0xFF) for i in range(4096))
    reps, rem = divmod(size, len(chunk))
    data = chunk * reps + chunk[:rem]
    return hashlib.sha256(data).hexdigest()


def _make_skewed_costs(
    rng: secrets.SystemRandom, dp: int, window_size: int, num_windows: int
) -> list[list[float]]:
    """Build randomized costs where one rank holds multiple heavy rows per window, plus ties."""
    costs: list[list[float]] = [[] for _ in range(dp)]
    for w in range(num_windows):
        heavy_rank = (w * 3) % dp
        tie_val = round(rng.uniform(40.0, 50.0), 4)
        for d in range(dp):
            row_costs: list[float] = []
            for i in range(window_size):
                if d == heavy_rank and i < min(3, window_size):
                    c = round(rng.uniform(80.0, 120.0), 4)
                elif i == window_size - 1 and d in (0, 1):
                    c = tie_val  # exact cross-rank tie for determinism testing
                else:
                    c = round(rng.uniform(1.0, 25.0), 4)
                row_costs.append(c)
            rng.shuffle(row_costs)
            costs[d].extend(row_costs)
    return costs


def _global_rank(dp_rank: int, cp_rank: int, dp: int, cp: int, cp_outer: bool) -> int:
    return cp_rank * dp + dp_rank if cp_outer else dp_rank * cp + cp_rank


def _check_mesh_observation(
    name: str, cfg: dict[str, Any], obs: dict[str, Any], errors: list[str]
) -> None:
    if obs.get("timed_out"):
        errors.append(f"{name}: timed out")
        return
    if obs.get("error"):
        errors.append(f"{name}: runtime error: {obs['error']}")
        return
    ranks_out = obs.get("ranks")
    dp = int(cfg["dp"])
    cp = int(cfg["cp"])
    cp_outer = bool(cfg["cp_outer"])
    window_size = int(cfg["window_size"])
    costs = cfg["costs"]
    seed = int(cfg["seed"])
    num_rows = len(costs[0])
    world_size = dp * cp

    if not isinstance(ranks_out, list) or len(ranks_out) != world_size:
        errors.append(f"{name}: expected {world_size} rank outputs")
        return
    for r in range(world_size):
        if not isinstance(ranks_out[r], list) or len(ranks_out[r]) != num_rows:
            errors.append(f"{name}: rank {r} produced wrong number of rows")
            return

    # 1. Bitwise CP peer agreement
    for d in range(dp):
        ref_r = _global_rank(d, 0, dp, cp, cp_outer)
        for c in range(1, cp):
            peer_r = _global_rank(d, c, dp, cp, cp_outer)
            if ranks_out[peer_r] != ranks_out[ref_r]:
                errors.append(f"{name}: CP peer mismatch for dp={d}, cp={c}")
                return

    # 2. Per-window conservation, content integrity, global min-max optimality, and locality
    total_moved = 0
    for w_start in range(0, num_rows, window_size):
        expected_ids = {
            (s, w_start + i) for s in range(dp) for i in range(window_size)
        }
        seen_ids: set[tuple[int, int]] = set()
        actual_step_max_sum = 0.0

        for k in range(window_size):
            step_owners: list[int] = []
            step_moves = 0
            step_max_cost = -1.0
            for d in range(dp):
                r = _global_rank(d, 0, dp, cp, cp_outer)
                row = ranks_out[r][w_start + k]
                s, orig_i = int(row["id"][0]), int(row["id"][1])
                if (s, orig_i) not in expected_ids:
                    errors.append(f"{name}: unexpected row {(s, orig_i)} in window {w_start}")
                    return
                if (s, orig_i) in seen_ids:
                    errors.append(f"{name}: duplicate row {(s, orig_i)} in window {w_start}")
                    return
                seen_ids.add((s, orig_i))

                expected_cost = float(costs[s][orig_i])
                if abs(float(row["cost"]) - expected_cost) > 1e-9:
                    errors.append(f"{name}: cost mismatch for {(s, orig_i)}")
                    return
                exp_dig = _expected_row_digests(s, orig_i, seed)
                for field in ("pixels_digest", "mask_digest", "nested_meta", "nested_weights_digest"):
                    if row.get(field) != exp_dig[field]:
                        errors.append(f"{name}: content integrity mismatch on {field} for {(s, orig_i)}")
                        return
                step_owners.append(s)
                if s != d:
                    step_moves += 1
                    total_moved += 1
                step_max_cost = max(step_max_cost, expected_cost)

            # Exact minimum-movement locality check for this step:
            min_moves = dp - len(set(step_owners))
            if step_moves != min_moves:
                errors.append(
                    f"{name}: window {w_start} step {k} moved {step_moves} rows, "
                    f"minimum possible is {min_moves}"
                )
                return
            actual_step_max_sum += step_max_cost

        if seen_ids != expected_ids:
            errors.append(f"{name}: multiset conservation failed in window {w_start}")
            return

        # Global min-max optimality check
        all_window_costs = sorted(
            (costs[s][w_start + i] for s in range(dp) for i in range(window_size)),
            reverse=True,
        )
        opt_sum = sum(all_window_costs[k * dp] for k in range(window_size))
        if actual_step_max_sum > opt_sum + 1e-6:
            errors.append(
                f"{name}: window {w_start} step-max sum {actual_step_max_sum:.4f} "
                f"exceeds global optimum {opt_sum:.4f}"
            )
            return

        # Must strictly beat LocalBalancer on skewed windows
        local_sorted = [
            sorted(costs[s][w_start : w_start + window_size], reverse=True)
            for s in range(dp)
        ]
        local_sum = sum(
            max(local_sorted[s][k] for s in range(dp)) for k in range(window_size)
        )
        if not (actual_step_max_sum < local_sum - 1e-6):
            errors.append(
                f"{name}: window {w_start} did not strictly beat LocalBalancer "
                f"(actual={actual_step_max_sum:.4f}, local={local_sum:.4f})"
            )
            return

    if total_moved == 0:
        errors.append(f"{name}: expected cross-rank movement > 0")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    repo_dir = Path(args.repo)
    worker_path = Path(args.worker)
    output_dir = Path(args.output)
    agent_uid = pwd.getpwnam("agent").pw_uid

    errors: list[str] = []
    reward = 0

    try:
        # 1. Confirm no residual agent processes remain
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)

        # 2. Safely snapshot candidate package (O_NOFOLLOW + fstat, root-owned read-only)
        with tempfile.TemporaryDirectory(prefix="tt-grade-") as staging_raw:
            staging = Path(staging_raw)
            os.chmod(staging, 0o755)
            candidate_root = staging / "candidate"
            candidate_root.mkdir(mode=0o755)
            snap = verifier_lib.copy_tree_nofollow(
                repo_dir / "torchtitan",
                candidate_root / "torchtitan",
                strict=False,
            )
            os.chmod(candidate_root, 0o555)

            # Upstream torchtitan tracks 5 non-Python doc/requirements symlinks under torchtitan/;
            # reject ANY other symlink (including agent-planted escapes) or unsafe entry.
            upstream_symlinks = {
                "experiments/graph_trainer/AGENTS.md",
                "models/flux/requirements-flux.txt",
                "models/kimi_k3/requirements.txt",
                "models/qwen3_5/requirements.txt",
                "rl/requirements.txt",
            }
            unsafe_entries = [
                e for e in snap["rejected_entries"]
                if e.get("reason") != "symlink" or str(e.get("path", "")) not in upstream_symlinks
            ]
            if unsafe_entries:
                errors.append(
                    f"unsafe candidate entries rejected during snapshot: {unsafe_entries[:5]}"
                )
            else:
                rng = secrets.SystemRandom()
                mesh_dp4_cp2 = {
                    "dp": 4,
                    "cp": 2,
                    "cp_outer": False,
                    "window_size": 4,
                    "costs": _make_skewed_costs(rng, dp=4, window_size=4, num_windows=2),
                    "seed": rng.randint(1, 10000),
                }
                mesh_dp2_cp2_outer = {
                    "dp": 2,
                    "cp": 2,
                    "cp_outer": True,
                    "window_size": 4,
                    "costs": _make_skewed_costs(rng, dp=2, window_size=4, num_windows=2),
                    "seed": rng.randint(1, 10000),
                }
                resume_dp3_cp1 = {
                    "dp": 3,
                    "cp": 1,
                    "cp_outer": False,
                    "window_size": 4,
                    "costs": _make_skewed_costs(rng, dp=3, window_size=4, num_windows=2),
                    "seed": rng.randint(1, 10000),
                    "resume_at": rng.choice([1, 2, 3, 5, 6, 7]),
                }
                single_tie = round(rng.uniform(10.0, 20.0), 4)
                single_costs = [
                    round(rng.uniform(1.0, 5.0), 4),
                    single_tie,
                    round(rng.uniform(30.0, 40.0), 4),
                    single_tie,
                ]
                local_tie = round(rng.uniform(10.0, 20.0), 4)
                local_costs = [
                    local_tie,
                    round(rng.uniform(1.0, 5.0), 4),
                    round(rng.uniform(30.0, 40.0), 4),
                    local_tie,
                    round(rng.uniform(50.0, 60.0), 4),
                ]
                mutual_swap_cfg = {
                    "size0": 4 * 1024 * 1024 + 137,
                    "seed0": rng.randint(1, 250),
                    "size1": 3 * 1024 * 1024 + 313,
                    "seed1": rng.randint(1, 250),
                }

                payload = {
                    "snapshot_dir": str(candidate_root),
                    "mesh_dp4_cp2": mesh_dp4_cp2,
                    "mesh_dp2_cp2_outer": mesh_dp2_cp2_outer,
                    "resume_dp3_cp1": resume_dp3_cp1,
                    "single_and_local": {
                        "single_costs": single_costs,
                        "single_seed": rng.randint(1, 10000),
                        "local_costs": local_costs,
                        "local_seed": rng.randint(1, 10000),
                    },
                    "mutual_swap": mutual_swap_cfg,
                }

                port = _free_port()
                res = verifier_lib.run_unprivileged_observation_worker(
                    worker_script=worker_path,
                    candidate_snapshot_dir=candidate_root,
                    input_payload=payload,
                    timeout_sec=360,
                    extra_env={
                        "GLOO_SOCKET_IFNAME": "lo",
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": str(port),
                        "OMP_NUM_THREADS": "1",
                    },
                    required_keys=(
                        "single_and_local",
                        "mesh_dp4_cp2",
                        "mesh_dp2_cp2_outer",
                        "resume_continuous",
                        "resume_restored",
                        "mutual_swap",
                        "close_unblock",
                        "wiring",
                    ),
                )
                obs = res["observations"]

                # Grade 1: Single-rank + ValueError + LocalBalancer non-regression
                sl = obs["single_and_local"]
                if not sl.get("exported_same_class"):
                    errors.append("GlobalBalancer not exported from torchtitan.components.data")
                if not sl.get("is_subclass"):
                    errors.append("GlobalBalancer is not a subclass of MicrobatchBalancer")
                if sl.get("dist_initialized"):
                    errors.append("single-rank test unexpectedly had dist initialized")
                if sl.get("missing_dp_ranks_exc") != "ValueError":
                    errors.append(
                        f"expected ValueError for dp_world_size>1 with dp_ranks=None, got {sl.get('missing_dp_ranks_exc')!r}"
                    )
                got_single_rows = sl.get("single_rank_out", [])
                got_single_ids = [r["id"][1] for r in got_single_rows]
                got_single_costs = [float(r["cost"]) for r in got_single_rows]
                if (
                    sorted(got_single_ids) != list(range(len(single_costs)))
                    or got_single_costs != sorted(single_costs, reverse=True)
                ):
                    errors.append(
                        f"single-rank order/conservation mismatch: ids={got_single_ids}, costs={got_single_costs}"
                    )
                for r in sl.get("single_rank_out", []):
                    exp_dig = _expected_row_digests(0, r["id"][1], payload["single_and_local"]["single_seed"])
                    for field in ("pixels_digest", "mask_digest", "nested_meta", "nested_weights_digest"):
                        if r.get(field) != exp_dig[field]:
                            errors.append(f"single-rank content mismatch on {field}")
                            break
                exp_local_order = sorted(
                    range(len(local_costs)), key=lambda i: (-local_costs[i], i)
                )
                got_local_order = [r["id"][1] for r in sl.get("local_balancer_out", [])]
                if got_local_order != exp_local_order:
                    errors.append(
                        f"LocalBalancer regression: got {got_local_order}, expected {exp_local_order}"
                    )

                # Grade 2: Multi-process mesh tests (dp=4,cp=2) and (dp=2,cp=2,cp_outer=True)
                _check_mesh_observation("mesh_dp4_cp2", mesh_dp4_cp2, obs["mesh_dp4_cp2"], errors)
                _check_mesh_observation(
                    "mesh_dp2_cp2_outer", mesh_dp2_cp2_outer, obs["mesh_dp2_cp2_outer"], errors
                )

                # Grade 3: Mid-window Grain checkpoint/resume parity on (dp=3, cp=1)
                _check_mesh_observation(
                    "resume_continuous", resume_dp3_cp1, obs["resume_continuous"], errors
                )
                _check_mesh_observation(
                    "resume_restored", resume_dp3_cp1, obs["resume_restored"], errors
                )
                if (
                    obs["resume_continuous"].get("ranks") is not None
                    and obs["resume_restored"].get("ranks") != obs["resume_continuous"].get("ranks")
                ):
                    errors.append("mid-window Grain get_state/set_state resume diverged from continuous run")

                # Grade 4a: Mutual-swap deadlock freedom with large heterogeneous payloads
                sw = obs["mutual_swap"]
                if sw.get("timed_out") or sw.get("error") or not sw.get("ranks"):
                    errors.append(f"mutual_swap failed: timed_out={sw.get('timed_out')}, error={sw.get('error')}")
                else:
                    r0, r1 = sw["ranks"][0], sw["ranks"][1]
                    exp_blobs = {
                        (0, 0): (mutual_swap_cfg["size0"], _expected_blob_digest(mutual_swap_cfg["size0"], mutual_swap_cfg["seed0"])),
                        (0, 1): (mutual_swap_cfg["size0"] + 384, _expected_blob_digest(mutual_swap_cfg["size0"] + 384, mutual_swap_cfg["seed0"] + 1)),
                        (1, 0): (mutual_swap_cfg["size1"], _expected_blob_digest(mutual_swap_cfg["size1"], mutual_swap_cfg["seed1"])),
                        (1, 1): (mutual_swap_cfg["size1"] + 420, _expected_blob_digest(mutual_swap_cfg["size1"] + 420, mutual_swap_cfg["seed1"] + 1)),
                    }
                    step0_ids = {tuple(r0[0]["id"]), tuple(r1[0]["id"])}
                    step1_ids = {tuple(r0[1]["id"]), tuple(r1[1]["id"])}
                    if step0_ids != {(0, 0), (0, 1)}:
                        errors.append(f"mutual_swap step 0 wrong set: {step0_ids}")
                    if step1_ids != {(1, 0), (1, 1)}:
                        errors.append(f"mutual_swap step 1 wrong set: {step1_ids}")
                    for row in (r0[0], r0[1], r1[0], r1[1]):
                        rid = (int(row["id"][0]), int(row["id"][1]))
                        exp_len, exp_dig = exp_blobs[rid]
                        if row["blob_len"] != exp_len or row["blob_digest"] != exp_dig:
                            errors.append(f"mutual_swap payload digest mismatch for {rid}")

                # Grade 4b: Graceful close() unblock (< 3s, RuntimeError, zero local fallback)
                cl = obs["close_unblock"]
                if cl.get("timed_out"):
                    errors.append("close_unblock timed out; balancer.close() did not unblock waiting peer")
                elif cl.get("exception_type") != "RuntimeError":
                    errors.append(
                        f"close_unblock expected RuntimeError, got {cl.get('exception_type')!r}"
                    )
                elif not cl.get("returned_value_is_none", False):
                    errors.append("close_unblock fell back to returning local data")
                elif cl.get("elapsed_sec") is None or float(cl["elapsed_sec"]) >= 3.0:
                    errors.append(f"close_unblock took too long: {cl.get('elapsed_sec')}s")

                # Grade 5: GrainDataLoader & Trainer wiring
                wr = obs["wiring"]
                if wr.get("loader_dp_ranks") != [10, 20]:
                    errors.append(f"GrainDataLoader did not forward dp_ranks: got {wr.get('loader_dp_ranks')!r}")
                if wr.get("loader_close_events") != ["balancer.close", "iterator.close"]:
                    errors.append(
                        f"GrainDataLoader.close() ordering wrong: got {wr.get('loader_close_events')!r}"
                    )
                tr = wr.get("trainer", {})
                if tr.get("dp_enabled", {}).get("dp_ranks") != [3, 7]:
                    errors.append(f"Trainer dp_enabled did not pass dp_ranks=[3, 7]: got {tr.get('dp_enabled')!r}")
                if (
                    not tr.get("dp_disabled", {}).get("has_dp_ranks_kwarg")
                    or tr.get("dp_disabled", {}).get("dp_ranks") is not None
                ):
                    errors.append(f"Trainer dp_disabled did not pass dp_ranks=None: got {tr.get('dp_disabled')!r}")

        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        if not errors:
            reward = 1
    except BaseException as exc:
        errors.append(f"grader exception: {type(exc).__name__}: {exc}")
        reward = 0

    verifier_lib.write_reward_atomic(output_dir / "reward.txt", reward, also_write_json=True)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
    else:
        print("PASS: all torchtitan-dp-global-balancer checks succeeded")
    return 0 if reward == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
