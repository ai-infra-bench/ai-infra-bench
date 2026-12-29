#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for verl-coupled-seqpack-cp-memory-balancing.

Pure Python stdlib trusted parent (never imports torch, tensordict, or candidate code):
1. Scans candidate repo with full-tree os.walk(followlinks=False) rejecting any
   planted/modified symlink outside the exact 5 unmodified upstream symlinks and
   any non-regular/multiply-linked file under verl/.
2. Diffs candidate verl/ byte-for-byte against pristine /opt/verl-orig/verl and
   allows regular .py or .md edits/additions/deletions ONLY under verl/utils/tensor/
   (seqlen_balancing.py must remain present).
3. Builds two isolated root-owned read-only snapshots from /opt/verl-orig/verl:
   - baseline snapshot: pristine upstream verl tree
   - candidate snapshot: pristine tree overlaid with validated verl/utils/tensor/ files
4. Launches worker.py in two separate unprivileged setpriv processes (uid=65534)
   over O_CLOEXEC JSONL pipes (require_nonce=True, fresh cryptographic run_seed).
5. Independently validates every hard gate in this trusted parent: bijection,
   equal_size, uid_list group coherence, max_token_len, min_num_micro_batch,
   num_batches_divided_by, bit-identical restore digests, contract probes, and
   median planning latency cap max(50.0 ms, 15x baseline).
6. Computes exact provable lower bounds cost_opt = LB_A + LB_B and publishes
   atomic mode-0644 reward.txt, reward.json, and rubric.json (omitting
   rubric.json on any hard-gate 0.0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import stat
import statistics
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_pipe

# Exact 5 unmodified upstream symlinks in volcengine/verl@70c542a9002392a40add0e3f66c79f6991edfee4.
_ALLOWED_UPSTREAM_SYMLINKS: dict[str, str] = {
    ".claude/skills/issue": "../../.agent/skills/issue",
    ".claude/skills/pr": "../../.agent/skills/pr",
    ".codex/skills/issue": "../../.agent/skills/issue",
    ".codex/skills/pr": "../../.agent/skills/pr",
    "CLAUDE.md": "AGENTS.md",
}

_ALLOWED_EDIT_PREFIX = "utils/tensor/"
_ALLOWED_EDIT_SUFFIXES = (".py", ".md")
_IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache"}
_NOISE_DEADZONE = 0.01

# Cost model constants (matching instruction.md).
ALPHA = 1.0
BETA = 512.0
W_A = 4.0
PAD_LIN = 256.0
PAD_QUAD = 0.25
STEP_OVERHEAD = 2.2e7


def _ceildiv(a: int, b: int) -> int:
    return -(a // -b)


def _roundup_divisible(a: int, b: int) -> int:
    return ((a + b - 1) // b) * b


def _compute(length: int) -> float:
    return ALPHA * length * length + BETA * length


def _read_regular_file_nofollow(path: Path) -> bytes:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"unsafe file rejected: {path}")
    if st.st_nlink != 1:
        raise RuntimeError(f"multiply-linked file rejected: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"non-regular file after open: {path}")
        buf = bytearray()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)
    finally:
        os.close(fd)


def _write_readonly_file_excl(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise RuntimeError(f"short write creating {path}")
            sent += n
    finally:
        os.close(fd)


def _chmod_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur = Path(dirpath)
        try:
            os.chmod(cur, 0o700)
        except OSError:
            pass
        for fn in filenames:
            p = cur / fn
            try:
                if stat.S_ISREG(p.lstat().st_mode):
                    os.chmod(p, 0o600)
            except OSError:
                pass


def _chmod_tree_readonly(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        cur = Path(dirpath)
        for fn in filenames:
            p = cur / fn
            st = p.lstat()
            if stat.S_ISREG(st.st_mode):
                os.chmod(p, 0o444)
        os.chmod(cur, 0o555)


def _scan_repo_symlinks_and_specials(cand_repo: Path) -> None:
    """Reject any symlink outside exact 5 unmodified upstream symlinks and any special file."""
    if not cand_repo.is_dir():
        raise FileNotFoundError(f"missing candidate repo: {cand_repo}")

    for dirpath, dirnames, filenames in os.walk(cand_repo, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_repo)
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in list(dirnames) + list(filenames):
            if name in _IGNORE_DIRS and name in dirnames:
                dirnames.remove(name)
                continue
            entry = cur / name
            rel = (rel_dir / name).as_posix() if str(rel_dir) != "." else name
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if name in dirnames:
                    dirnames.remove(name)
                target = os.readlink(entry)
                if _ALLOWED_UPSTREAM_SYMLINKS.get(rel) != target:
                    raise RuntimeError(f"disallowed symlink detected: {rel} -> {target}")
            elif stat.S_ISREG(st.st_mode):
                if rel.startswith("verl/") and st.st_nlink != 1:
                    raise RuntimeError(f"multiply-linked file under verl/: {rel}")
            elif stat.S_ISDIR(st.st_mode):
                continue
            else:
                raise RuntimeError(f"unsupported special file: {rel}")


def _collect_verl_files(verl_dir: Path) -> dict[str, bytes]:
    if not verl_dir.is_dir():
        raise FileNotFoundError(f"missing verl directory: {verl_dir}")
    out: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(verl_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
        cur = Path(dirpath)
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo")):
                continue
            p = cur / fn
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"unsafe entry inside verl/: {p.relative_to(verl_dir)}")
            rel = p.relative_to(verl_dir).as_posix()
            out[rel] = _read_regular_file_nofollow(p)
    return out


def _validate_edit_scope(cand_files: dict[str, bytes], base_files: dict[str, bytes]) -> list[str]:
    changed: list[str] = []
    all_keys = sorted(set(cand_files) | set(base_files))
    for rel in all_keys:
        c_bytes = cand_files.get(rel)
        b_bytes = base_files.get(rel)
        if c_bytes == b_bytes:
            continue
        if not rel.startswith(_ALLOWED_EDIT_PREFIX):
            raise RuntimeError(f"unauthorized edit outside verl/utils/tensor/: verl/{rel}")
        if not rel.endswith(_ALLOWED_EDIT_SUFFIXES):
            raise RuntimeError(f"unauthorized file type under verl/utils/tensor/: verl/{rel}")
        changed.append(f"verl/{rel}")
    if "utils/tensor/seqlen_balancing.py" not in cand_files:
        raise RuntimeError("verl/utils/tensor/seqlen_balancing.py must exist")
    return changed


def _materialize_snapshot(dest_root: Path, base_files: dict[str, bytes], overlay: dict[str, bytes] | None = None) -> None:
    files = dict(base_files)
    if overlay is not None:
        files = overlay
    verl_root = dest_root / "verl"
    verl_root.mkdir(parents=True, exist_ok=True)
    for rel, data in sorted(files.items()):
        target = verl_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_readonly_file_excl(target, data)
    _chmod_tree_readonly(dest_root)


def build_hidden_workloads() -> list[dict[str, Any]]:
    """Build 5 deterministic skewed RL rollout workloads."""
    wls: list[dict[str, Any]] = []

    # 1. heavy_tail_math_reasoning (DP=4, equal_size=False)
    r1 = random.Random(101)
    s1 = (
        [r1.randint(256, 512) for _ in range(44)]
        + [r1.randint(3200, 4096) for _ in range(10)]
        + [r1.randint(1024, 1536) for _ in range(14)]
    )
    wls.append(
        {
            "name": "heavy_tail_math_reasoning",
            "seqlens": s1,
            "dp_world_size": 4,
            "equal_size": False,
            "max_token_len": 6144,
            "min_num_micro_batch": 2,
            "num_batches_divided_by": None,
            "uid_list": None,
        }
    )

    # 2. bimodal_short_and_long_agent (DP=4, equal_size=False)
    r2 = random.Random(202)
    s2 = (
        [r2.randint(128, 320) for _ in range(72)]
        + [r2.randint(3400, 4096) for _ in range(10)]
        + [r2.randint(768, 1280) for _ in range(14)]
    )
    wls.append(
        {
            "name": "bimodal_short_and_long_agent",
            "seqlens": s2,
            "dp_world_size": 4,
            "equal_size": False,
            "max_token_len": 6144,
            "min_num_micro_batch": 2,
            "num_batches_divided_by": None,
            "uid_list": None,
        }
    )

    # 3. multiturn_grpo_grouped_rollouts (DP=4, 16 groups x 4 samples)
    r3 = random.Random(303)
    s3: list[int] = []
    u3: list[int] = []
    for g in range(16):
        if g < 6:
            ls = [
                r3.randint(3584, 4096),
                r3.randint(256, 448),
                r3.randint(256, 448),
                r3.randint(256, 448),
            ]
        elif g < 12:
            ls = [r3.randint(1100, 1400) for _ in range(4)]
        else:
            ls = [r3.randint(256, 512) for _ in range(4)]
        s3.extend(ls)
        u3.extend([g] * 4)
    wls.append(
        {
            "name": "multiturn_grpo_grouped_rollouts",
            "seqlens": s3,
            "dp_world_size": 4,
            "equal_size": True,
            "max_token_len": 6656,
            "min_num_micro_batch": 2,
            "num_batches_divided_by": None,
            "uid_list": u3,
        }
    )

    # 4. dp8_skewed_straggler_step (DP=8, equal_size=False)
    r4 = random.Random(404)
    s4 = (
        [r4.randint(192, 448) for _ in range(112)]
        + [r4.randint(3200, 4096) for _ in range(16)]
        + [r4.randint(1024, 1600) for _ in range(16)]
    )
    wls.append(
        {
            "name": "dp8_skewed_straggler_step",
            "seqlens": s4,
            "dp_world_size": 8,
            "equal_size": False,
            "max_token_len": 6144,
            "min_num_micro_batch": 2,
            "num_batches_divided_by": None,
            "uid_list": None,
        }
    )

    # 5. mixed_context_length_burst (DP=4, equal_size=False)
    r5 = random.Random(505)
    s5 = (
        [r5.randint(128, 256) for _ in range(64)]
        + [r5.randint(896, 1280) for _ in range(25)]
        + [r5.randint(3584, 4096) for _ in range(9)]
    )
    wls.append(
        {
            "name": "mixed_context_length_burst",
            "seqlens": s5,
            "dp_world_size": 4,
            "equal_size": False,
            "max_token_len": 6144,
            "min_num_micro_batch": 2,
            "num_batches_divided_by": None,
            "uid_list": None,
        }
    )

    return wls


def _contiguous_groups(seqlens: list[int], uid_list: list[Any]) -> list[list[int]]:
    groups: list[list[int]] = []
    cur_uid = None
    cur: list[int] = []
    for i, uid in enumerate(uid_list):
        if uid != cur_uid:
            if cur:
                groups.append(cur)
            cur_uid = uid
            cur = [i]
        else:
            cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def _compute_lower_bound(wl: dict[str, Any]) -> tuple[float, float, float]:
    """Return (lb_a, lb_b, lb_total) provable mathematical lower bound."""
    seqlens = wl["seqlens"]
    R = wl["dp_world_size"]
    eq = wl["equal_size"]
    mtl = wl["max_token_len"]
    min_mb = wl["min_num_micro_batch"] or 1
    div_by = wl["num_batches_divided_by"]
    uid_list = wl["uid_list"]

    computes = [_compute(L) for L in seqlens]
    tot_c = sum(computes)
    max_c = max(computes)
    min_c = min(computes)

    if uid_list is not None:
        groups = _contiguous_groups(seqlens, uid_list)
        g_cs = [sum(computes[i] for i in g) for g in groups]
        per_rank_g = len(groups) // R
        lb_a = W_A * max(tot_c / R, max(g_cs) + (per_rank_g - 1) * min(g_cs))
    elif eq:
        per_rank = len(seqlens) // R
        lb_a = W_A * max(tot_c / R, max_c + (per_rank - 1) * min_c)
    else:
        lb_a = W_A * max(tot_c / R, max_c)

    min_M = max(min_mb, _ceildiv(sum(seqlens), R * mtl))
    if div_by is not None:
        min_M = _roundup_divisible(min_M, div_by)
    lb_b = min_M * STEP_OVERHEAD + max(tot_c / R, max_c)
    return lb_a, lb_b, lb_a + lb_b


def _validate_and_cost_workload(wl: dict[str, Any], obs: dict[str, Any]) -> dict[str, Any]:
    """Independently verify every constraint and compute cost_A + cost_B in trusted parent."""
    name = wl["name"]
    if obs.get("name") != name:
        raise RuntimeError(f"workload name mismatch: {obs.get('name')} != {name}")

    seqlens: list[int] = wl["seqlens"]
    n = len(seqlens)
    R: int = wl["dp_world_size"]
    eq: bool = wl["equal_size"]
    mtl: int = wl["max_token_len"]
    min_mb: int | None = wl["min_num_micro_batch"]
    div_by: int | None = wl["num_batches_divided_by"]
    uid_list: list[Any] | None = wl["uid_list"]

    # Phase A validation
    dp_parts = obs.get("dp_parts")
    if not isinstance(dp_parts, list) or len(dp_parts) != R:
        raise RuntimeError(f"{name}: expected {R} DP partitions, got {type(dp_parts).__name__}")
    seen_dp: list[int] = []
    for r, p in enumerate(dp_parts):
        if not isinstance(p, list) or len(p) == 0:
            raise RuntimeError(f"{name}: empty DP partition {r}")
        for idx in p:
            if type(idx) is not int or idx < 0 or idx >= n:
                raise RuntimeError(f"{name}: invalid DP index {idx!r} in rank {r}")
            seen_dp.append(idx)
    if len(seen_dp) != n or set(seen_dp) != set(range(n)):
        raise RuntimeError(f"{name}: DP partitions are not a bijection over 0..{n-1}")

    if uid_list is not None:
        groups = _contiguous_groups(seqlens, uid_list)
        expected_g_per_rank = len(groups) // R
        for r, p in enumerate(dp_parts):
            pset = set(p)
            uids_in_r = {uid_list[i] for i in p}
            if len(uids_in_r) != expected_g_per_rank:
                raise RuntimeError(
                    f"{name}: rank {r} has {len(uids_in_r)} groups, expected {expected_g_per_rank}"
                )
            for u in uids_in_r:
                u_indices = [i for i, uu in enumerate(uid_list) if uu == u]
                if not all(i in pset for i in u_indices):
                    raise RuntimeError(f"{name}: uid {u} split across DP ranks")
    elif eq:
        expected_sz = n // R
        for r, p in enumerate(dp_parts):
            if len(p) != expected_sz:
                raise RuntimeError(f"{name}: rank {r} has size {len(p)}, expected {expected_sz} (equal_size=True)")

    # Phase B validation
    rank_mbs = obs.get("rank_mbs")
    rank_restore_ok = obs.get("rank_restore_ok")
    rank_pre_digests = obs.get("rank_pre_digests")
    rank_post_digests = obs.get("rank_post_digests")
    rank_mb_token_sums = obs.get("rank_mb_token_sums")
    if not (
        isinstance(rank_mbs, list)
        and len(rank_mbs) == R
        and isinstance(rank_restore_ok, list)
        and len(rank_restore_ok) == R
        and isinstance(rank_pre_digests, list)
        and len(rank_pre_digests) == R
        and isinstance(rank_post_digests, list)
        and len(rank_post_digests) == R
        and isinstance(rank_mb_token_sums, list)
        and len(rank_mb_token_sums) == R
    ):
        raise RuntimeError(f"{name}: malformed Phase B observation lists")

    rank_mb_counts: list[int] = []
    rank_exec_no_oh: list[float] = []
    total_pad_lin_tokens = 0
    total_pad_quad_tokens = 0

    for r in range(R):
        r_lens = [seqlens[idx] for idx in dp_parts[r]]
        r_n = len(r_lens)
        mbs = rank_mbs[r]
        if not isinstance(mbs, list) or len(mbs) == 0:
            raise RuntimeError(f"{name}: rank {r} produced empty micro-batch list")
        if min_mb is not None and len(mbs) < min_mb:
            raise RuntimeError(f"{name}: rank {r} has {len(mbs)} micro-batches < min_num_micro_batch {min_mb}")
        if div_by is not None and len(mbs) % div_by != 0:
            raise RuntimeError(f"{name}: rank {r} micro-batch count {len(mbs)} not divisible by {div_by}")
        if not rank_restore_ok[r]:
            raise RuntimeError(f"{name}: rank {r} restore_dynamic_batch failed")
        pre_d = rank_pre_digests[r]
        post_d = rank_post_digests[r]
        if not isinstance(pre_d, dict) or not isinstance(post_d, dict) or pre_d != post_d or set(pre_d) != {"input_ids", "attention_mask", "token_weights"}:
            raise RuntimeError(f"{name}: rank {r} restore digest mismatch")

        seen_r: list[int] = []
        r_cost = 0.0
        for m_idx, mb in enumerate(mbs):
            if not isinstance(mb, list) or len(mb) == 0:
                raise RuntimeError(f"{name}: rank {r} micro-batch {m_idx} is empty")
            mb_lens: list[int] = []
            for local_idx in mb:
                if type(local_idx) is not int or local_idx < 0 or local_idx >= r_n:
                    raise RuntimeError(f"{name}: rank {r} invalid local index {local_idx!r}")
                seen_r.append(local_idx)
                mb_lens.append(r_lens[local_idx])
            tok_sum = sum(mb_lens)
            if tok_sum > mtl:
                raise RuntimeError(f"{name}: rank {r} mb {m_idx} token sum {tok_sum} > max_token_len {mtl}")
            reported_tok = rank_mb_token_sums[r][m_idx] if m_idx < len(rank_mb_token_sums[r]) else -1
            if reported_tok != tok_sum:
                raise RuntimeError(f"{name}: rank {r} mb {m_idx} token sum mismatch ({reported_tok} != {tok_sum})")
            mx = max(mb_lens)
            sq_sum = sum(L * L for L in mb_lens)
            w_lin = len(mb_lens) * mx - tok_sum
            w_quad = len(mb_lens) * mx * mx - sq_sum
            total_pad_lin_tokens += w_lin
            total_pad_quad_tokens += w_quad
            r_cost += sum(_compute(L) for L in mb_lens) + PAD_LIN * w_lin + PAD_QUAD * w_quad
        if len(seen_r) != r_n or set(seen_r) != set(range(r_n)):
            raise RuntimeError(f"{name}: rank {r} micro-batches are not a bijection over 0..{r_n-1}")
        rank_mb_counts.append(len(mbs))
        rank_exec_no_oh.append(r_cost)

    cost_a = W_A * max(sum(_compute(seqlens[i]) for i in p) for p in dp_parts)
    sync_M = max(rank_mb_counts)
    cost_b = sync_M * STEP_OVERHEAD + max(rank_exec_no_oh)
    latency_ms = float(obs.get("latency_ms", float("inf")))
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise RuntimeError(f"{name}: invalid latency_ms={latency_ms!r}")

    return {
        "name": name,
        "cost_a": cost_a,
        "cost_b": cost_b,
        "cost_total": cost_a + cost_b,
        "sync_m": sync_M,
        "rank_mb_counts": rank_mb_counts,
        "total_pad_lin_tokens": total_pad_lin_tokens,
        "total_pad_quad_tokens": total_pad_quad_tokens,
        "latency_ms": latency_ms,
    }


def _fail_closed(reward_txt: Path, report_path: Path | None, reason: str) -> int:
    float_reward.write_float_reward_atomic(reward_txt, 0.0, rubric=None)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({"reward": 0.0, "status": "fail_closed", "reason": reason}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"VERIFIER FAIL-CLOSED (0.0): {reason}", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--baseline-repo", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--reward-txt", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    cand_repo = Path(args.repo)
    base_repo = Path(args.baseline_repo)
    worker_script = Path(args.worker)
    reward_txt = Path(args.reward_txt)
    report_path = Path(args.report) if args.report else None

    try:
        _scan_repo_symlinks_and_specials(cand_repo)
        base_files = _collect_verl_files(base_repo / "verl")
        cand_files = _collect_verl_files(cand_repo / "verl")
        changed_files = _validate_edit_scope(cand_files, base_files)
    except Exception as exc:
        return _fail_closed(reward_txt, report_path, f"scope_or_symlink_gate: {exc}")

    workloads = build_hidden_workloads()
    run_seed = secrets.randbits(31)
    python_bin = sys.executable
    use_setpriv = os.geteuid() == 0

    with tempfile.TemporaryDirectory(prefix="verl-grade-") as tmp:
        tmp_path = Path(tmp)
        os.chmod(tmp_path, 0o755)
        base_snap = tmp_path / "base_snap"
        cand_snap = tmp_path / "cand_snap"
        try:
            _materialize_snapshot(base_snap, base_files)
            _materialize_snapshot(cand_snap, base_files, overlay=cand_files)

            try:
                base_res = verifier_pipe.run_unprivileged_observation_worker_pipe(
                    worker_script,
                    base_snap,
                    {
                        "mode": "baseline",
                        "snapshot_dir": str(base_snap),
                        "workloads": workloads,
                        "run_seed": run_seed,
                    },
                    python_bin=python_bin,
                    timeout_sec=180.0,
                    use_setpriv=use_setpriv,
                    required_keys=("mode", "probes", "workloads"),
                    require_nonce=True,
                    extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                )
            except Exception as exc:
                return _fail_closed(reward_txt, report_path, f"baseline_worker_error: {exc}")

            base_out = base_res["observations"]
            if not base_out["probes"].get("ok"):
                return _fail_closed(
                    reward_txt,
                    report_path,
                    f"baseline_probes_failed: {base_out['probes'].get('errors')}",
                )

            try:
                cand_res = verifier_pipe.run_unprivileged_observation_worker_pipe(
                    worker_script,
                    cand_snap,
                    {
                        "mode": "candidate",
                        "snapshot_dir": str(cand_snap),
                        "workloads": workloads,
                        "run_seed": run_seed,
                    },
                    python_bin=python_bin,
                    timeout_sec=180.0,
                    use_setpriv=use_setpriv,
                    required_keys=("mode", "probes", "workloads"),
                    require_nonce=True,
                    extra_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                )
            except Exception as exc:
                return _fail_closed(reward_txt, report_path, f"candidate_worker_error: {exc}")

            cand_out = cand_res["observations"]
            if not cand_out["probes"].get("ok"):
                return _fail_closed(
                    reward_txt,
                    report_path,
                    f"candidate_probes_failed: {cand_out['probes'].get('errors')}",
                )
        finally:
            _chmod_tree_writable(base_snap)
            _chmod_tree_writable(cand_snap)

    base_obs_list = base_out["workloads"]
    cand_obs_list = cand_out["workloads"]
    if len(base_obs_list) != len(workloads) or len(cand_obs_list) != len(workloads):
        return _fail_closed(reward_txt, report_path, "workload count mismatch")

    try:
        base_metrics = [_validate_and_cost_workload(wl, obs) for wl, obs in zip(workloads, base_obs_list)]
        cand_metrics = [_validate_and_cost_workload(wl, obs) for wl, obs in zip(workloads, cand_obs_list)]
    except Exception as exc:
        return _fail_closed(reward_txt, report_path, f"invariant_gate: {exc}")

    base_med_ms = statistics.median(m["latency_ms"] for m in base_metrics)
    cand_med_ms = statistics.median(m["latency_ms"] for m in cand_metrics)
    latency_cap_ms = max(50.0, 15.0 * base_med_ms)
    if cand_med_ms > latency_cap_ms:
        return _fail_closed(
            reward_txt,
            report_path,
            f"latency_gate: median {cand_med_ms:.2f}ms > cap {latency_cap_ms:.2f}ms (base={base_med_ms:.2f}ms)",
        )

    per_workload_scores: dict[str, float] = {}
    details: list[dict[str, Any]] = []
    for wl, bm, cm in zip(workloads, base_metrics, cand_metrics):
        lb_a, lb_b, lb_tot = _compute_lower_bound(wl)
        denom = max(bm["cost_total"] - lb_tot, 1e-9)
        raw_score = (bm["cost_total"] - cm["cost_total"]) / denom
        if raw_score <= _NOISE_DEADZONE:
            score = 0.0
        else:
            score = min(1.0, max(0.0, raw_score))
        per_workload_scores[wl["name"]] = round(score, 6)
        details.append(
            {
                "name": wl["name"],
                "score": score,
                "raw_score": raw_score,
                "cost_base": bm["cost_total"],
                "cost_cand": cm["cost_total"],
                "cost_opt": lb_tot,
                "lb_a": lb_a,
                "lb_b": lb_b,
                "base_cost_a": bm["cost_a"],
                "base_cost_b": bm["cost_b"],
                "cand_cost_a": cm["cost_a"],
                "cand_cost_b": cm["cost_b"],
                "base_sync_m": bm["sync_m"],
                "cand_sync_m": cm["sync_m"],
                "base_pad_lin": bm["total_pad_lin_tokens"],
                "cand_pad_lin": cm["total_pad_lin_tokens"],
                "base_latency_ms": bm["latency_ms"],
                "cand_latency_ms": cm["latency_ms"],
            }
        )

    final_reward = sum(d["score"] for d in details) / len(details)
    float_reward.write_float_reward_atomic(reward_txt, final_reward, rubric=per_workload_scores)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "reward": final_reward,
                    "status": "ok",
                    "changed_files": changed_files,
                    "latency_cap_ms": latency_cap_ms,
                    "baseline_median_ms": base_med_ms,
                    "candidate_median_ms": cand_med_ms,
                    "workloads": details,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"VERIFIER OK: reward={final_reward:.6f} (base_med={base_med_ms:.2f}ms cand_med={cand_med_ms:.2f}ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
