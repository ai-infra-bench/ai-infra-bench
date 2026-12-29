#!/usr/bin/env python3
"""Trusted root-parent Mode A Roofline verifier for torchtitan-rl-sparse-xor-delta-codec.

Pure stdlib trusted parent (never imports torch, numpy, or candidate code):
1. Scans candidate repo with full-tree os.walk(followlinks=False) rejecting planted
   symlinks and special files (allowing only exact unchanged upstream symlinks).
2. Builds two root-owned read-only snapshots from pristine /opt/torchtitan-orig:
   - baseline snapshot: pristine torchtitan tree (zero candidate code)
   - candidate snapshot: pristine tree overlaid ONLY with
     torchtitan/rl/transport/model_state_dict.py,
     torchtitan/rl/transport/model_state_dict_delta_encoding.py, and optional
     new sibling pure-Python helper modules inside torchtitan/rl/transport/.
   Rejects edits/additions/deletions to any other file inside torchtitan/.
3. Runs two strictly separated unprivileged worker phases over O_CLOEXEC pipes:
   - baseline: captures ground-truth raw-byte sha256 digests, theoretical zero-order
     Shannon entropy floors, and same-CPU single-thread reference sparse-diff scan
     latency (t_ref_scan_s) for a fresh cryptographic run_seed.
   - candidate: runs hard-gate correctness/validation/bounded-scratch checks and
     the 4 Mode A benchmark workloads, verifying torch/numpy/time/gc identities and
     reading raw tensor bytes via pre-import saved ctypes/hashlib hooks.
4. Grades strictly in this trusted parent and publishes atomic mode-0644
   reward.txt, reward.json, and rubric.json (omitting rubric.json on hard-gate 0.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import float_reward
import verifier_pipe

WORKLOAD_NAMES: tuple[str, ...] = (
    "sparse_bf16_1pct",
    "low_ulp_bf16_3pct",
    "mixed_unchanged_active",
    "fp32_bf16_heterogeneous",
)

ALLOWED_TRANSPORT_REL_PATHS: frozenset[str] = frozenset(
    {
        "rl/transport/model_state_dict.py",
        "rl/transport/model_state_dict_delta_encoding.py",
    }
)

UPSTREAM_ROOT_SYMLINKS: dict[str, str] = {
    "AGENTS.md": ".claude/CLAUDE.md",
    "requirements-dev.txt": ".ci/docker/requirements-dev.txt",
    "requirements.txt": ".ci/docker/requirements.txt",
}

EXPECTED_VALIDATION_KEYS: tuple[str, ...] = (
    "reg_partial_0_3",
    "recv_partial_0_3",
    "reg_partial_1_2",
    "recv_partial_1_2",
    "mixed_devices",
    "bad_divisor_0",
    "bad_divisor_-1",
)

EXPECTED_MULTI_GROUP_KEYS: dict[str, list[str]] = {
    "0": ["wq"],
    "2": ["wk", "wv"],
    "5": ["wo"],
}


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


def _scan_repo_full_tree(cand_root: Path, base_root: Path) -> None:
    """Reject planted/modified symlinks and special files across cand_root."""
    if not cand_root.exists():
        raise FileNotFoundError(f"missing candidate repo root: {cand_root}")

    for dirpath, dirnames, filenames in os.walk(cand_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(cand_root)
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in list(dirnames) + list(filenames):
            entry = cur / name
            rel = rel_dir / name if str(rel_dir) != "." else Path(name)
            rel_posix = rel.as_posix()
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                if name in dirnames:
                    dirnames.remove(name)
                if rel_posix == "torchtitan/rl/transport" or rel_posix.startswith("torchtitan/rl/transport/"):
                    raise RuntimeError(f"symlink rejected in torchtitan/rl/transport: {rel_posix}")
                target = os.readlink(entry)
                if len(rel.parts) == 1 and UPSTREAM_ROOT_SYMLINKS.get(name) == target:
                    continue
                base_entry = base_root / rel
                try:
                    bst = base_entry.lstat()
                    if stat.S_ISLNK(bst.st_mode) and os.readlink(base_entry) == target:
                        continue
                except FileNotFoundError:
                    pass
                raise RuntimeError(f"symlink rejected in candidate repo: {rel_posix} -> {target}")
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                raise RuntimeError(f"unsupported special file rejected in candidate repo: {rel_posix}")


def _read_tree_regular_files(pkg_root: Path) -> tuple[dict[str, bytes], dict[str, str]]:
    """Read regular files (excluding __pycache__/*.pyc) and upstream symlinks under pkg_root."""
    files: dict[str, bytes] = {}
    symlinks: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(pkg_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(pkg_root)
        for d in list(dirnames):
            dp = cur / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                dirnames.remove(d)
                rel = (rel_dir / d if str(rel_dir) != "." else Path(d)).as_posix()
                symlinks[rel] = os.readlink(dp)
                continue
            if not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"non-directory rejected in torchtitan: {dp}")
            if d == "__pycache__":
                dirnames.remove(d)
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            fp = cur / f
            rel = (rel_dir / f if str(rel_dir) != "." else Path(f)).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                symlinks[rel] = os.readlink(fp)
                continue
            files[rel] = _read_regular_file_nofollow(fp)
    return files, symlinks


def _is_allowed_new_helper_rel_path(rel: str) -> bool:
    """Permit new sibling pure-Python helper modules inside torchtitan/rl/transport/."""
    prefix = "rl/transport/"
    if not rel.startswith(prefix):
        return False
    filename = rel[len(prefix) :]
    if "/" in filename or not filename.endswith(".py"):
        return False
    stem = filename[:-3]
    if stem in ("__init__", "__main__", "sitecustomize", "usercustomize"):
        return False
    return stem.isidentifier()


def _is_allowed_transport_doc_path(rel: str) -> bool:
    """Permit harmless documentation edits (e.g. MODEL_STATE_DICT_TRANSPORT.md) inside rl/transport/."""
    prefix = "rl/transport/"
    if not rel.startswith(prefix):
        return False
    filename = rel[len(prefix) :]
    return "/" not in filename and filename.endswith(".md")


def _build_snapshots(
    baseline_repo: Path,
    cand_repo: Path,
    base_snap: Path,
    cand_snap: Path,
) -> list[str]:
    """Build read-only baseline and restricted-overlay candidate snapshots."""
    _scan_repo_full_tree(cand_repo, baseline_repo)

    base_pkg = baseline_repo / "torchtitan"
    cand_pkg = cand_repo / "torchtitan"
    if not base_pkg.is_dir():
        raise FileNotFoundError(f"missing baseline torchtitan under {baseline_repo}")
    if not cand_pkg.is_dir():
        raise FileNotFoundError(f"missing candidate torchtitan under {cand_repo}")

    base_files, base_syms = _read_tree_regular_files(base_pkg)
    cand_files, cand_syms = _read_tree_regular_files(cand_pkg)

    unauthorized: list[str] = []
    allowed_new_helpers: list[str] = []

    if cand_syms != base_syms:
        for rel in sorted(set(base_syms) | set(cand_syms)):
            if base_syms.get(rel) != cand_syms.get(rel):
                unauthorized.append(f"torchtitan/{rel} (symlink changed)")

    for rel in sorted(set(base_files) | set(cand_files)):
        if rel in ALLOWED_TRANSPORT_REL_PATHS or _is_allowed_transport_doc_path(rel):
            continue
        in_b = rel in base_files
        in_c = rel in cand_files
        if in_c and not in_b:
            if _is_allowed_new_helper_rel_path(rel):
                allowed_new_helpers.append(rel)
            else:
                unauthorized.append(f"torchtitan/{rel} (added)")
        elif in_b and not in_c:
            unauthorized.append(f"torchtitan/{rel} (deleted)")
        elif hashlib.sha256(base_files[rel]).digest() != hashlib.sha256(cand_files[rel]).digest():
            unauthorized.append(f"torchtitan/{rel} (modified)")

    def _materialize(dest_root: Path, file_map: dict[str, bytes]) -> None:
        dest_pkg = dest_root / "torchtitan"
        dest_pkg.mkdir(parents=True, exist_ok=True)
        os.chmod(dest_root, 0o755)
        os.chmod(dest_pkg, 0o755)
        for rel in sorted(file_map):
            dst = dest_pkg / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            _write_readonly_file_excl(dst, file_map[rel])
        for dirpath, _dirnames, _filenames in os.walk(dest_root, topdown=False):
            os.chmod(dirpath, 0o555)

    _materialize(base_snap, base_files)

    overlay_files = dict(base_files)
    for rel in ALLOWED_TRANSPORT_REL_PATHS:
        if rel in cand_files:
            overlay_files[rel] = cand_files[rel]
    for rel in allowed_new_helpers:
        overlay_files[rel] = cand_files[rel]
    _materialize(cand_snap, overlay_files)

    return unauthorized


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


def _grade_observations(
    base_obs: dict[str, Any],
    cand_obs: dict[str, Any],
    cand_snap: Path,
) -> tuple[float, dict[str, Any] | None, list[str], dict[str, Any]]:
    """Validate all hard gates and compute continuous Mode A roofline score."""
    failures: list[str] = []

    expected_prefix = str((cand_snap / "torchtitan" / "rl" / "transport").resolve())
    for key in ("loaded_msd_py", "loaded_enc_py"):
        loaded = str(cand_obs.get(key, ""))
        if not loaded.startswith(expected_prefix):
            failures.append(f"import leak: {key}={loaded!r} outside {expected_prefix!r}")

    tamper_flags = cand_obs.get("tamper_flags", [])
    if tamper_flags:
        failures.append(f"anti-tamper violation: {tamper_flags}")

    if cand_obs.get("num_threads_after", 1) != 1:
        failures.append(f"torch num_threads changed to {cand_obs.get('num_threads_after')}")
    if cand_obs.get("active_threads_after", 1) > 8:
        failures.append(f"unexpected leftover threads: {cand_obs.get('active_threads_after')}")

    checks = cand_obs.get("checks", {})
    gt = base_obs.get("correctness_gt", {})

    # 1. public_contract
    pc = checks.get("public_contract", {})
    if pc.get("errors"):
        failures.append(f"public_contract: {pc['errors']}")

    # 2. bit_exact_special_values
    sv = checks.get("bit_exact_special_values", {})
    if sv.get("error"):
        failures.append(f"bit_exact_special_values: {sv['error']}")
    else:
        if sv.get("staging_sha256") != gt.get("special_new_sha256"):
            failures.append("bit_exact_special_values: staging sha256 mismatch")
        if sv.get("per_key_sha256") != gt.get("special_per_key_sha256"):
            failures.append("bit_exact_special_values: reconstructed tensor sha256 mismatch")
        if sv.get("tr_alloc_calls", 0) < 1 or sv.get("gn_alloc_calls", 0) < 1:
            failures.append("bit_exact_special_values: allocate callback not invoked")

    # 3. cross_window_and_reuse
    cw = checks.get("cross_window_and_reuse", {})
    if cw.get("error"):
        failures.append(f"cross_window_and_reuse: {cw['error']}")
    else:
        if cw.get("staging_sha256") != gt.get("cross_window_new_sha256"):
            failures.append("cross_window_and_reuse: staging sha256 mismatch")
        if cw.get("gen_sha256") != gt.get("cross_window_new_sha256"):
            failures.append("cross_window_and_reuse: reconstructed sha256 mismatch after payload.zero_()")
        if cw.get("emitted_offsets") != [0, 16]:
            failures.append(f"cross_window_and_reuse: expected emitted_offsets=[0, 16], got {cw.get('emitted_offsets')}")
        if cw.get("len_enc") != 3:
            failures.append(f"cross_window_and_reuse: expected 3 encode entries (with None), got {cw.get('len_enc')}")

    # 4. unchanged_omission
    un = checks.get("unchanged_omission", {})
    if un.get("error"):
        failures.append(f"unchanged_omission: {un['error']}")
    else:
        expected_none = [i not in gt.get("unchanged_changed_indices", []) for i in range(6)]
        if un.get("is_none_flags") != expected_none:
            failures.append(
                f"unchanged_omission: expected is_none={expected_none}, got {un.get('is_none_flags')}"
            )
        if un.get("rebuilt_sha256") != gt.get("unchanged_new_sha256"):
            failures.append("unchanged_omission: reconstructed sha256 mismatch")

    # 5. multi_piece_multi_group
    mg = checks.get("multi_piece_multi_group", {})
    if mg.get("error"):
        failures.append(f"multi_piece_multi_group: {mg['error']}")
    else:
        if mg.get("batch_keys") != EXPECTED_MULTI_GROUP_KEYS:
            failures.append(
                f"multi_piece_multi_group: expected batch_keys={EXPECTED_MULTI_GROUP_KEYS}, got {mg.get('batch_keys')}"
            )
        if mg.get("per_key_sha256") != gt.get("multi_group_per_key_sha256"):
            failures.append("multi_piece_multi_group: reconstructed tensor sha256 mismatch after 0xFF reuse")

    # 6. compress_decompress
    cd = checks.get("compress_decompress", {})
    if cd.get("error"):
        failures.append(f"compress_decompress: {cd['error']}")
    else:
        if cd.get("comp_calls", 0) < 1 or cd.get("decomp_calls", 0) < 1:
            failures.append("compress_decompress: compress/decompress hooks were not invoked")
        if cd.get("gen_sha256") != gt.get("cross_window_new_sha256"):
            failures.append("compress_decompress: reconstructed sha256 mismatch")

    # 7. overflow_fallback
    ov = checks.get("overflow_fallback", {})
    if ov.get("error"):
        failures.append(f"overflow_fallback: {ov['error']}")
    else:
        if not ov.get("enc1_is_none"):
            failures.append("overflow_fallback: encode() did not return None on window capacity overflow")
        if ov.get("staging_after_over_sha256") != gt.get("overflow_over_sha256"):
            failures.append("overflow_fallback: staging was not updated to new values on overflow")
        if ov.get("gen_after_ok_sha256") != gt.get("overflow_ok_sha256"):
            failures.append("overflow_fallback: subsequent push after overflow failed to reconstruct new bytes")
        if ov.get("staging_after_ok_sha256") != gt.get("overflow_ok_sha256"):
            failures.append("overflow_fallback: staging mismatch after subsequent push")

    # 8. validation_errors
    ve = checks.get("validation_errors", {})
    if ve.get("errors"):
        failures.append(f"validation_errors: {ve['errors']}")
    v_res = ve.get("results", {})
    for vk in EXPECTED_VALIDATION_KEYS:
        if not v_res.get(vk):
            failures.append(f"validation_errors: missing expected ValueError for {vk}")

    # 9. bounded_scratch
    bs = checks.get("bounded_scratch", {})
    if bs.get("error"):
        failures.append(f"bounded_scratch: {bs['error']}")
    else:
        nbytes = int(bs.get("staging_nbytes", 0))
        div = int(bs.get("capacity_divisor", 16))
        alloc_calls = int(bs.get("alloc_calls", 0))
        alloc_bytes = int(bs.get("alloc_bytes", 0))
        send_budget = int(bs.get("send_budget", 0))
        max_temp = int(bs.get("max_single_temp_bytes", 0))
        max_alloc_allowed = int(3.5 * (nbytes / div)) + 4096
        max_budget_allowed = int(4.5 * (nbytes / div)) + 4096
        max_temp_allowed = int(0.70 * nbytes)
        if alloc_calls < 1 or alloc_bytes <= 0:
            failures.append(f"bounded_scratch: allocate callback not genuinely used (calls={alloc_calls}, bytes={alloc_bytes})")
        if alloc_bytes > max_alloc_allowed:
            failures.append(
                f"bounded_scratch: allocate bytes {alloc_bytes} exceeded bounded budget {max_alloc_allowed}"
            )
        if send_budget <= 0 or send_budget > max_budget_allowed:
            failures.append(
                f"bounded_scratch: send_budget {send_budget} outside (0, {max_budget_allowed}]"
            )
        if max_temp > max_temp_allowed:
            failures.append(
                f"bounded_scratch: single temporary stage allocation {max_temp} exceeded windowed cap {max_temp_allowed}"
            )

    # 10. Benchmark workloads (hard-gate exact bytes + continuous Mode A score)
    w_summary: dict[str, Any] = {}
    rubric_workloads: dict[str, float] = {}
    scores: list[float] = []

    base_ws = base_obs.get("workloads", {})
    cand_ws = cand_obs.get("workloads", {})
    for wname in WORKLOAD_NAMES:
        bw = base_ws.get(wname)
        cw_item = cand_ws.get(wname)
        if not bw or not cw_item:
            failures.append(f"workload {wname}: missing observations")
            continue
        if cw_item.get("error"):
            failures.append(f"workload {wname}: {cw_item['error']}")
            continue
        if cw_item.get("gen_sha256") != bw.get("gen_sha256"):
            failures.append(f"workload {wname}: reconstructed tensor sha256 mismatch")
            continue
        if cw_item.get("staging_sha256") != bw.get("staging_sha256"):
            failures.append(f"workload {wname}: staging buffer sha256 mismatch")
            continue
        if cw_item.get("tr_alloc_calls", 0) < 1 or cw_item.get("gn_alloc_calls", 0) < 1:
            failures.append(f"workload {wname}: allocate callback not invoked")
            continue
        if wname == "mixed_unchanged_active" and cw_item.get("none_count") != 6:
            failures.append(
                f"workload {wname}: expected 6 None entries for unchanged pieces, got {cw_item.get('none_count')}"
            )
            continue

        wire_bytes = int(cw_item.get("wire_bytes", 0))
        if wire_bytes <= 0:
            failures.append(f"workload {wname}: wire_bytes must be > 0, got {wire_bytes}")
            continue
        entropy_floor = float(bw["entropy_floor_bytes"])
        t_ref = float(bw["t_ref_scan_s"])
        t_cand = float(cw_item["t_cand_s"])
        if not (math.isfinite(t_ref) and t_ref > 0 and math.isfinite(t_cand) and t_cand > 0):
            failures.append(f"workload {wname}: invalid timings t_ref={t_ref}, t_cand={t_cand}")
            continue

        wire_eff = min(1.0, max(0.0, entropy_floor / wire_bytes))
        speed_eff = min(1.0, max(0.0, t_ref / t_cand))
        score_w = round(math.sqrt(wire_eff * speed_eff), 6)
        scores.append(score_w)
        rubric_workloads[wname] = score_w
        w_summary[wname] = {
            "wire_bytes": wire_bytes,
            "entropy_floor_bytes": round(entropy_floor, 2),
            "bytes_per_change": round(wire_bytes / max(int(bw["total_changes"]), 1), 3),
            "wire_eff": round(wire_eff, 6),
            "t_ref_scan_ms": round(t_ref * 1000.0, 3),
            "t_cand_ms": round(t_cand * 1000.0, 3),
            "speed_eff": round(speed_eff, 6),
            "score": score_w,
            "none_count": int(cw_item.get("none_count", 0)),
            "record_count": int(cw_item.get("record_count", 0)),
        }

    if failures or len(scores) != len(WORKLOAD_NAMES):
        return 0.0, None, failures, w_summary

    total_score = round(sum(scores) / len(scores), 6)
    mean_wire = round(sum(w["wire_eff"] for w in w_summary.values()) / len(w_summary), 6)
    mean_speed = round(sum(w["speed_eff"] for w in w_summary.values()) / len(w_summary), 6)
    rubric = {
        "workloads": rubric_workloads,
        "wire_efficiency": mean_wire,
        "speed_efficiency": mean_speed,
    }
    return total_score, rubric, [], w_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Candidate torchtitan repo root")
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

    run_seed = 2026000 + secrets.randbelow(100000)
    worker_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    report: dict[str, Any] = {
        "status": "fail",
        "reward": 0.0,
        "run_seed": run_seed,
        "hard_gate_failures": [],
        "workloads": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="torchtitan-delta-grade-") as raw_tmp:
            tmp_dir = Path(raw_tmp)
            os.chmod(tmp_dir, 0o755)
            try:
                base_snap = tmp_dir / "base-snap"
                cand_snap = tmp_dir / "cand-snap"
                unauthorized = _build_snapshots(args.baseline_repo, args.repo, base_snap, cand_snap)
                if unauthorized:
                    report["hard_gate_failures"] = [
                        f"unauthorized modification outside torchtitan/rl/transport/: {p}"
                        for p in unauthorized
                    ]
                    report["status"] = "hard_gate_failed"
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, 0.0, rubric=None
                    )
                else:
                    # Phase 1: pristine baseline worker over O_CLOEXEC pipe
                    base_run = verifier_pipe.run_unprivileged_observation_worker_pipe(
                        args.worker,
                        base_snap,
                        {
                            "phase": "baseline",
                            "snapshot_dir": str(base_snap),
                            "seed": run_seed,
                        },
                        python_bin=args.python,
                        timeout_sec=180,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "workloads", "correctness_gt"),
                    )
                    # Phase 2: isolated candidate worker over O_CLOEXEC pipe
                    cand_run = verifier_pipe.run_unprivileged_observation_worker_pipe(
                        args.worker,
                        cand_snap,
                        {
                            "phase": "candidate",
                            "snapshot_dir": str(cand_snap),
                            "seed": run_seed,
                        },
                        python_bin=args.python,
                        timeout_sec=180,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "checks", "workloads", "tamper_flags"),
                    )

                    score, rubric, failures, w_summary = _grade_observations(
                        base_run["observations"],
                        cand_run["observations"],
                        cand_snap,
                    )
                    report["workloads"] = w_summary
                    report["hard_gate_failures"] = failures
                    report["status"] = "ok" if not failures else "hard_gate_failed"
                    report["bounded_scratch"] = cand_run["observations"].get("checks", {}).get("bounded_scratch")
                    report["reward"] = float_reward.write_float_reward_atomic(
                        args.reward_txt, score, rubric=rubric
                    )
            finally:
                _restore_writable(tmp_dir)
    except Exception as exc:
        report["status"] = "grader_error"
        report["hard_gate_failures"] = [f"{type(exc).__name__}: {exc}"]
        report["reward"] = float_reward.write_float_reward_atomic(
            args.reward_txt, 0.0, rubric=None
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
