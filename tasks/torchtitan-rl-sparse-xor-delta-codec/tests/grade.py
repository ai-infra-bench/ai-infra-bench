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
3. Orchestrates five strictly separated unprivileged phases over O_CLOEXEC pipes:
   - Phase 1 (baseline): computes per-round ground-truth salted SHA-256 digests,
     zero-order Shannon entropy floors, and pre-run symmetric single-thread
     reference sparse-diff scan latency across independent `(old_seed, delta_seed)`
     pairs for every round.
   - Phase 2 (candidate_encode): Landlock-restricted unprivileged encode-only
     process; constructs `local_tensors` only after `register_trainer()` finishes
     so candidate code never sees `local_tensors`/`delta_seed` outside the parent
     timer; parent directly measures `wire_bytes` and `t_enc_s`, reaps ALL
     `uid=65534` processes via `verifier_lib.terminate_agent_processes`, and
     sweeps shared temp dirs.
   - Phase 3 (candidate_scratch): read-only Landlock + RLIMIT_FSIZE 512 MiB
     scratch worker with 16 randomized mutations; parent polls `/proc/*/status`
     `VmRSS` (covering `RssAnon + RssShmem + RssFile`) every 5ms, verifies
     `staging_big` spot-digest, stages emitted records for decode verification,
     and reaps all `uid=65534` processes.
   - Phase 4 (candidate_decode): freshly spawned Landlock-restricted decode-only
     process that NEVER receives `delta_seed` or sees `new_raw`/`encode()`, runs
     zero candidate code during prep, reconstructs both correctness/scratch and
     all 4×6 benchmark rounds strictly from parent-staged 0o444 raw payload bytes,
     and returns salted SHA-256 digests computed inside the parent-timed window.
   - Phase 5 (baseline_probe): post-run symmetric reference scan probe on the
     same CPU (with automatic retry on transient CPU steal drift > 1.75x).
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
import interactive_session
import verifier_lib
import verifier_pipe

WORKLOAD_NAMES: tuple[str, ...] = (
    "sparse_bf16_1pct",
    "low_ulp_bf16_3pct",
    "mixed_unchanged_active",
    "fp32_bf16_heterogeneous",
)

CORRECTNESS_CHECKS: tuple[str, ...] = (
    "bit_exact_special_values",
    "cross_window_and_reuse",
    "unchanged_omission",
    "multi_piece_multi_group",
    "compress_decompress",
    "overflow_fallback",
)

N_ROUNDS = 6  # round 0 = distinct warmup, rounds 1..5 = 5 distinct timed & verified rounds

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


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    return float(s[len(s) // 2])


def _reap_unprivileged_uid(uid: int) -> None:
    """Reap ALL processes belonging to unprivileged worker UID (including setsid daemons)."""
    if os.geteuid() != 0:
        return
    verifier_lib.terminate_agent_processes(uid, max_rounds=50)


def _run_split_candidate_pipeline(
    args: argparse.Namespace,
    tmp_dir: Path,
    cand_snap: Path,
    worker_env: dict[str, str],
    old_seed: int,
    delta_seed: int,
    corr_salt: str,
    round_old_seeds: dict[str, list[int]],
    round_delta_seeds: dict[str, list[int]],
    round_salts: dict[str, list[str]],
    base_obs: dict[str, Any],
) -> tuple[list[str], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run strictly separated encode -> scratch -> decode unprivileged workers."""
    failures: list[str] = []
    expected_prefix = str((cand_snap / "torchtitan" / "rl" / "transport").resolve())
    running_as_root = os.geteuid() == 0
    unpriv_uid = 65534

    payload_dir = tmp_dir / "staged-payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(payload_dir, 0o755)

    corr_enc: dict[str, tuple[dict[str, Any], bytes]] = {}
    bench_enc: dict[str, list[dict[str, Any]]] = {w: [] for w in WORKLOAD_NAMES}
    contract_ok = False

    # ------------------------------------------------------------------
    # Phase 2: Unprivileged candidate_encode worker (NO decode in process)
    # ------------------------------------------------------------------
    if running_as_root:
        _reap_unprivileged_uid(unpriv_uid)
        interactive_session.sweep_uid_shared_tmp(unpriv_uid, exempt_roots=(tmp_dir,))

    enc_worker = interactive_session.InteractivePipeWorker(
        args.worker,
        cand_snap,
        {
            "phase": "candidate_encode",
            "snapshot_dir": str(cand_snap),
            "old_seed": old_seed,
            "delta_seed": delta_seed,
            "correctness_salt": corr_salt,
        },
        python_bin=args.python,
        extra_env=worker_env,
    )
    try:
        cv_resp, _, _, _ = enc_worker.request({"cmd": "check_contract_and_validation"}, timeout_sec=60.0)
        if cv_resp.get("tamper_flags"):
            failures.append(f"encode anti-tamper violation: {cv_resp['tamper_flags']}")
        pc_errs = cv_resp.get("public_contract", {}).get("errors", [])
        if pc_errs:
            failures.append(f"public_contract: {pc_errs}")
        ve_errs = cv_resp.get("validation_errors", {}).get("errors", [])
        if ve_errs:
            failures.append(f"validation_errors: {ve_errs}")
        v_res = cv_resp.get("validation_errors", {}).get("results", {})
        for vk in EXPECTED_VALIDATION_KEYS:
            if not v_res.get(vk):
                failures.append(f"validation_errors: missing expected ValueError for {vk}")

        contract_ok = not pc_errs and not cv_resp.get("tamper_flags")
        if contract_ok:
            for cname in CORRECTNESS_CHECKS:
                r_hdr, r_bin, _, _ = enc_worker.request(
                    {"cmd": "encode_correctness", "check_name": cname}, timeout_sec=60.0
                )
                corr_enc[cname] = (r_hdr, r_bin)
                if r_hdr.get("error"):
                    failures.append(f"{cname} (encode): {r_hdr['error']}")

            for wname in WORKLOAD_NAMES:
                for r_idx in range(N_ROUNDS):
                    # Step 1: register_trainer with ONLY old_seed (no local_tensors or delta_seed!)
                    pt_hdr, _, _, _ = enc_worker.request(
                        {
                            "cmd": "prep_encode_trainer",
                            "workload": wname,
                            "old_seed": round_old_seeds[wname][r_idx],
                        },
                        timeout_sec=60.0,
                    )
                    if not pt_hdr.get("ready"):
                        failures.append(f"workload {wname} round[{r_idx}] prep_encode_trainer: {pt_hdr.get('error')}")
                        bench_enc[wname].append({"error": pt_hdr.get("error", "prep_encode_trainer failed")})
                        continue

                    # Step 2: build local_tensors from delta_seed (ZERO candidate code invoked!)
                    pi_hdr, _, _, _ = enc_worker.request(
                        {
                            "cmd": "prep_encode_inputs",
                            "delta_seed": round_delta_seeds[wname][r_idx],
                        },
                        timeout_sec=60.0,
                    )
                    if not pi_hdr.get("ready"):
                        failures.append(f"workload {wname} round[{r_idx}] prep_encode_inputs: {pi_hdr.get('error')}")
                        bench_enc[wname].append({"error": pi_hdr.get("error", "prep_encode_inputs failed")})
                        continue

                    # Step 3: parent-timed encode + salted digest + raw payload bytes
                    e_hdr, e_bin, t_enc_s, _ = enc_worker.request(
                        {"cmd": "run_encode_round", "salt": round_salts[wname][r_idx]},
                        timeout_sec=120.0,
                    )
                    if e_hdr.get("error"):
                        failures.append(f"workload {wname} round[{r_idx}] encode: {e_hdr['error']}")
                        bench_enc[wname].append({"error": e_hdr["error"]})
                        continue

                    rec_meta = list(e_hdr.get("records_meta", []))
                    declared_bytes = sum(int(m.get("byte_len", 0)) for m in rec_meta)
                    if declared_bytes != len(e_bin):
                        failures.append(
                            f"workload {wname} round[{r_idx}]: payload byte length mismatch "
                            f"(declared={declared_bytes} != received={len(e_bin)})"
                        )
                        bench_enc[wname].append({"error": "payload byte length mismatch"})
                        continue

                    p_path = payload_dir / f"{wname}_r{r_idx}.bin"
                    _write_readonly_file_excl(p_path, e_bin)
                    bench_enc[wname].append(
                        {
                            "error": "",
                            "t_enc_s": t_enc_s,
                            "wire_bytes": len(e_bin),
                            "none_count": int(e_hdr.get("none_count", 0)),
                            "record_count": int(e_hdr.get("record_count", 0)),
                            "tr_alloc_calls": int(e_hdr.get("tr_alloc_calls", 0)),
                            "staging_salted_sha256": str(e_hdr.get("staging_salted_sha256", "")),
                            "records_meta": rec_meta,
                            "payload_path": str(p_path),
                        }
                    )

        fin_enc, _, _, _ = enc_worker.request({"cmd": "finish"}, timeout_sec=30.0)
        for key in ("loaded_msd_py", "loaded_enc_py"):
            loaded = str(fin_enc.get(key, ""))
            if not loaded.startswith(expected_prefix):
                failures.append(f"encode import leak: {key}={loaded!r} outside {expected_prefix!r}")
        if fin_enc.get("tamper_flags"):
            failures.append(f"encode anti-tamper violation: {fin_enc['tamper_flags']}")
        if fin_enc.get("num_threads_after", 1) != 1:
            failures.append(f"encode torch num_threads changed to {fin_enc.get('num_threads_after')}")
        if fin_enc.get("active_threads_after", 1) > 8:
            failures.append(f"encode unexpected leftover threads: {fin_enc.get('active_threads_after')}")
    finally:
        enc_worker.close()
        _reap_unprivileged_uid(unpriv_uid)

    if running_as_root:
        leaked = interactive_session.sweep_uid_shared_tmp(unpriv_uid, exempt_roots=(tmp_dir,))
        if leaked:
            failures.append(f"encode worker left shared-tmp side-channel artifacts: {leaked[:5]}")

    # ------------------------------------------------------------------
    # Phase 3: Dedicated 512 MiB bounded_scratch worker + /proc VmRSS poll
    # ------------------------------------------------------------------
    scratch_obs: dict[str, Any] = {}
    scratch_decode_spec: dict[str, Any] | None = None
    if contract_ok:
        scratch_delta_seed = secrets.randbits(48)
        scratch_salt = secrets.token_hex(16)
        scr_worker = interactive_session.InteractivePipeWorker(
            args.worker,
            cand_snap,
            {
                "phase": "candidate_scratch",
                "snapshot_dir": str(cand_snap),
            },
            python_bin=args.python,
            extra_env=worker_env,
        )
        try:
            ps_hdr, _, _, _ = scr_worker.request(
                {
                    "cmd": "prep_scratch",
                    "scratch_delta_seed": scratch_delta_seed,
                    "scratch_salt": scratch_salt,
                },
                timeout_sec=60.0,
            )
            if not ps_hdr.get("ready"):
                failures.append(f"bounded_scratch prep: {ps_hdr.get('error')}")
            else:
                expected_spot_sha = str(ps_hdr.get("expected_spot_sha256", ""))
                spot_indices = list(ps_hdr.get("spot_indices", []))
                rss_uid = unpriv_uid if running_as_root else os.geteuid()
                rss_before = interactive_session.sum_uid_private_rss_bytes(rss_uid)
                rs_hdr, rs_bin, _, peak_rss = scr_worker.request(
                    {"cmd": "run_scratch"},
                    timeout_sec=120.0,
                    poll_rss_uid=rss_uid,
                    poll_interval_s=0.005,
                )
                peak_rss_delta = max(0, peak_rss - rss_before) if (rss_before >= 0 and peak_rss >= 0) else -1
                scratch_obs = {k: v for k, v in rs_hdr.items() if k != "records_meta"}
                scratch_obs["rss_before_bytes"] = rss_before
                scratch_obs["peak_rss_bytes"] = peak_rss
                scratch_obs["peak_rss_delta_bytes"] = peak_rss_delta
                scratch_obs["landlock"] = ps_hdr.get("landlock")

                if rs_hdr.get("error"):
                    failures.append(f"bounded_scratch: {rs_hdr['error']}")
                else:
                    if rs_hdr.get("tamper_flags"):
                        failures.append(f"scratch anti-tamper violation: {rs_hdr['tamper_flags']}")
                    nbytes = int(rs_hdr.get("staging_nbytes", 0))
                    div = int(rs_hdr.get("capacity_divisor", 16))
                    alloc_calls = int(rs_hdr.get("alloc_calls", 0))
                    alloc_bytes = int(rs_hdr.get("alloc_bytes", 0))
                    send_budget = int(rs_hdr.get("send_budget", 0))
                    max_temp = int(rs_hdr.get("max_single_temp_bytes", 0))
                    max_alloc_allowed = int(3.5 * (nbytes / div)) + 4096
                    max_budget_allowed = int(4.5 * (nbytes / div)) + 4096
                    max_temp_allowed = int(0.70 * nbytes)
                    max_rss_delta_allowed = int(0.75 * nbytes)

                    if rs_hdr.get("staging_spot_sha256") != expected_spot_sha:
                        failures.append("bounded_scratch: staging_big mutated words were not updated accurately")
                    rec_meta_s = list(rs_hdr.get("records_meta", []))
                    if not rec_meta_s or len(rs_bin) == 0:
                        failures.append("bounded_scratch: encode emitted empty delta records despite 16 mutations")
                    else:
                        s_path = payload_dir / "scratch_payload.bin"
                        _write_readonly_file_excl(s_path, rs_bin)
                        scratch_decode_spec = {
                            "staging_nbytes": nbytes,
                            "capacity_divisor": div,
                            "spot_indices": spot_indices,
                            "scratch_salt": scratch_salt,
                            "expected_spot_sha256": expected_spot_sha,
                            "payload_path": str(s_path),
                            "records_meta": rec_meta_s,
                        }

                    if alloc_calls < 1 or alloc_bytes <= 0:
                        failures.append(
                            f"bounded_scratch: allocate callback not genuinely used (calls={alloc_calls}, bytes={alloc_bytes})"
                        )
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
                    if peak_rss_delta >= 0 and peak_rss_delta > max_rss_delta_allowed:
                        failures.append(
                            f"bounded_scratch: /proc peak VmRSS delta {peak_rss_delta} exceeded "
                            f"windowed cap {max_rss_delta_allowed} (before={rss_before}, peak={peak_rss})"
                        )
            try:
                scr_worker.request({"cmd": "finish"}, timeout_sec=15.0)
            except Exception:
                pass
        finally:
            scr_worker.close()
            _reap_unprivileged_uid(unpriv_uid)

        if running_as_root:
            leaked_s = interactive_session.sweep_uid_shared_tmp(unpriv_uid, exempt_roots=(tmp_dir,))
            if leaked_s:
                failures.append(f"scratch worker left shared-tmp artifacts: {leaked_s[:5]}")

    os.chmod(payload_dir, 0o555)

    # ------------------------------------------------------------------
    # Phase 4: Fresh unprivileged candidate_decode worker (NO delta_seed!)
    # ------------------------------------------------------------------
    corr_dec: dict[str, dict[str, Any]] = {}
    bench_dec: dict[str, list[dict[str, Any]]] = {w: [] for w in WORKLOAD_NAMES}
    gt = base_obs.get("correctness_gt", {})
    if contract_ok:
        dec_worker = interactive_session.InteractivePipeWorker(
            args.worker,
            cand_snap,
            {
                "phase": "candidate_decode",
                "snapshot_dir": str(cand_snap),
                "old_seed": old_seed,
                "correctness_salt": corr_salt,
                "payload_dir": str(payload_dir),
            },
            python_bin=args.python,
            extra_env=worker_env,
        )
        try:
            for cname in CORRECTNESS_CHECKS:
                enc_hdr, enc_bin = corr_enc.get(cname, ({"error": "missing encode"}, b""))
                if enc_hdr.get("error"):
                    continue
                dec_req: dict[str, Any] = {
                    "cmd": "decode_correctness",
                    "check_name": cname,
                    "records_meta": enc_hdr.get("records_meta", []),
                }
                if cname == "overflow_fallback":
                    dec_req["base_state_hex"] = str(gt.get("overflow_over_hex", ""))
                d_hdr, _, _, _ = dec_worker.request(dec_req, enc_bin, timeout_sec=60.0)
                corr_dec[cname] = d_hdr
                if d_hdr.get("error"):
                    failures.append(f"{cname} (decode): {d_hdr['error']}")

            if scratch_decode_spec is not None:
                ds_hdr, _, _, _ = dec_worker.request(
                    {
                        "cmd": "decode_scratch",
                        "staging_nbytes": scratch_decode_spec["staging_nbytes"],
                        "capacity_divisor": scratch_decode_spec["capacity_divisor"],
                        "spot_indices": scratch_decode_spec["spot_indices"],
                        "scratch_salt": scratch_decode_spec["scratch_salt"],
                        "payload_path": scratch_decode_spec["payload_path"],
                        "records_meta": scratch_decode_spec["records_meta"],
                    },
                    timeout_sec=120.0,
                )
                if ds_hdr.get("error"):
                    failures.append(f"bounded_scratch (decode): {ds_hdr['error']}")
                elif ds_hdr.get("gen_spot_sha256") != scratch_decode_spec["expected_spot_sha256"]:
                    failures.append("bounded_scratch (decode): decoded 512 MiB mutated words mismatch")

            for wname in WORKLOAD_NAMES:
                for r_idx, enc_item in enumerate(bench_enc[wname]):
                    if enc_item.get("error"):
                        bench_dec[wname].append({"error": enc_item["error"]})
                        continue
                    pd_hdr, _, _, _ = dec_worker.request(
                        {
                            "cmd": "prep_decode_round",
                            "workload": wname,
                            "old_seed": round_old_seeds[wname][r_idx],
                            "payload_path": enc_item["payload_path"],
                            "records_meta": enc_item["records_meta"],
                        },
                        timeout_sec=60.0,
                    )
                    if not pd_hdr.get("ready"):
                        failures.append(f"workload {wname} round[{r_idx}] prep_decode: {pd_hdr.get('error')}")
                        bench_dec[wname].append({"error": pd_hdr.get("error", "prep_decode failed")})
                        continue
                    rd_hdr, _, t_dec_s, _ = dec_worker.request(
                        {"cmd": "run_decode_round", "salt": round_salts[wname][r_idx]},
                        timeout_sec=120.0,
                    )
                    if rd_hdr.get("error"):
                        failures.append(f"workload {wname} round[{r_idx}] decode: {rd_hdr['error']}")
                        bench_dec[wname].append({"error": rd_hdr["error"]})
                        continue
                    bench_dec[wname].append(
                        {
                            "error": "",
                            "t_dec_s": t_dec_s,
                            "gn_alloc_calls": int(rd_hdr.get("gn_alloc_calls", 0)),
                            "gen_salted_sha256": rd_hdr.get("gen_salted_sha256", {}),
                        }
                    )

            fin_dec, _, _, _ = dec_worker.request({"cmd": "finish"}, timeout_sec=30.0)
            for key in ("loaded_msd_py", "loaded_enc_py"):
                loaded = str(fin_dec.get(key, ""))
                if not loaded.startswith(expected_prefix):
                    failures.append(f"decode import leak: {key}={loaded!r} outside {expected_prefix!r}")
            if fin_dec.get("tamper_flags"):
                failures.append(f"decode anti-tamper violation: {fin_dec['tamper_flags']}")
            if fin_dec.get("num_threads_after", 1) != 1:
                failures.append(f"decode torch num_threads changed to {fin_dec.get('num_threads_after')}")
            if fin_dec.get("active_threads_after", 1) > 8:
                failures.append(f"decode unexpected leftover threads: {fin_dec.get('active_threads_after')}")
        finally:
            dec_worker.close()
            _reap_unprivileged_uid(unpriv_uid)

    # Verify correctness hard gates in trusted parent
    if contract_ok:
        sv_e = corr_enc.get("bit_exact_special_values", ({}, b""))[0]
        sv_d = corr_dec.get("bit_exact_special_values", {})
        if not sv_e.get("error") and not sv_d.get("error"):
            if sv_e.get("staging_sha256") != gt.get("special_new_sha256"):
                failures.append("bit_exact_special_values: staging sha256 mismatch")
            if sv_d.get("per_key_sha256") != gt.get("special_per_key_sha256"):
                failures.append("bit_exact_special_values: reconstructed tensor sha256 mismatch")
            if sv_e.get("tr_alloc_calls", 0) < 1 or sv_d.get("gn_alloc_calls", 0) < 1:
                failures.append("bit_exact_special_values: allocate callback not invoked")

        cw_e = corr_enc.get("cross_window_and_reuse", ({}, b""))[0]
        cw_d = corr_dec.get("cross_window_and_reuse", {})
        if not cw_e.get("error") and not cw_d.get("error"):
            if cw_e.get("staging_sha256") != gt.get("cross_window_new_sha256"):
                failures.append("cross_window_and_reuse: staging sha256 mismatch")
            if cw_d.get("gen_sha256") != gt.get("cross_window_new_sha256"):
                failures.append("cross_window_and_reuse: reconstructed sha256 mismatch after payload.zero_()")
            if cw_e.get("emitted_offsets") != [0, 16]:
                failures.append(f"cross_window_and_reuse: expected emitted_offsets=[0, 16], got {cw_e.get('emitted_offsets')}")
            if cw_e.get("len_enc") != 3:
                failures.append(f"cross_window_and_reuse: expected 3 encode entries (with None), got {cw_e.get('len_enc')}")

        un_e = corr_enc.get("unchanged_omission", ({}, b""))[0]
        un_d = corr_dec.get("unchanged_omission", {})
        if not un_e.get("error") and not un_d.get("error"):
            expected_none = [i not in gt.get("unchanged_changed_indices", []) for i in range(6)]
            if un_e.get("is_none_flags") != expected_none:
                failures.append(f"unchanged_omission: expected is_none={expected_none}, got {un_e.get('is_none_flags')}")
            if un_d.get("rebuilt_sha256") != gt.get("unchanged_new_sha256"):
                failures.append("unchanged_omission: reconstructed sha256 mismatch")

        mg_e = corr_enc.get("multi_piece_multi_group", ({}, b""))[0]
        mg_d = corr_dec.get("multi_piece_multi_group", {})
        if not mg_e.get("error") and not mg_d.get("error"):
            if mg_d.get("batch_keys") != EXPECTED_MULTI_GROUP_KEYS:
                failures.append(
                    f"multi_piece_multi_group: expected batch_keys={EXPECTED_MULTI_GROUP_KEYS}, got {mg_d.get('batch_keys')}"
                )
            if mg_d.get("per_key_sha256") != gt.get("multi_group_per_key_sha256"):
                failures.append("multi_piece_multi_group: reconstructed tensor sha256 mismatch after 0xFF reuse")

        cd_e = corr_enc.get("compress_decompress", ({}, b""))[0]
        cd_d = corr_dec.get("compress_decompress", {})
        if not cd_e.get("error") and not cd_d.get("error"):
            if cd_e.get("comp_calls", 0) < 1 or cd_d.get("decomp_calls", 0) < 1:
                failures.append("compress_decompress: compress/decompress hooks were not invoked")
            if cd_d.get("gen_sha256") != gt.get("cross_window_new_sha256"):
                failures.append("compress_decompress: reconstructed sha256 mismatch")

        ov_e = corr_enc.get("overflow_fallback", ({}, b""))[0]
        ov_d = corr_dec.get("overflow_fallback", {})
        if not ov_e.get("error") and not ov_d.get("error"):
            if not ov_e.get("enc1_is_none"):
                failures.append("overflow_fallback: encode() did not return None on window capacity overflow")
            if ov_e.get("staging_after_over_sha256") != gt.get("overflow_over_sha256"):
                failures.append("overflow_fallback: staging was not updated to new values on overflow")
            if ov_d.get("gen_after_ok_sha256") != gt.get("overflow_ok_sha256"):
                failures.append("overflow_fallback: subsequent push after overflow failed to reconstruct new bytes")
            if ov_e.get("staging_after_ok_sha256") != gt.get("overflow_ok_sha256"):
                failures.append("overflow_fallback: staging mismatch after subsequent push")

    return failures, scratch_obs, bench_enc, bench_dec


def _score_benchmarks(
    base_obs: dict[str, Any],
    post_probe_s: dict[str, float],
    bench_enc: dict[str, list[dict[str, Any]]],
    bench_dec: dict[str, list[dict[str, Any]]],
    prior_failures: list[str],
) -> tuple[float, dict[str, Any] | None, list[str], dict[str, Any]]:
    failures = list(prior_failures)
    w_summary: dict[str, Any] = {}
    rubric_workloads: dict[str, float] = {}
    scores: list[float] = []

    base_ws = base_obs.get("workloads", {})
    for wname in WORKLOAD_NAMES:
        bw = base_ws.get(wname)
        enc_rounds = bench_enc.get(wname, [])
        dec_rounds = bench_dec.get(wname, [])
        if not bw or len(enc_rounds) != N_ROUNDS or len(dec_rounds) != N_ROUNDS:
            failures.append(f"workload {wname}: incomplete rounds")
            continue

        rounds_gt = bw.get("rounds", [])
        if len(rounds_gt) != N_ROUNDS:
            failures.append(f"workload {wname}: missing baseline round ground truth")
            continue

        t_cand_list: list[float] = []
        wire_eff_list: list[float] = []
        wire_bytes_list: list[int] = []
        entropy_list: list[float] = []
        changes_list: list[int] = []
        round_ok = True

        for r_idx in range(N_ROUNDS):
            er = enc_rounds[r_idx]
            dr = dec_rounds[r_idx]
            gt_r = rounds_gt[r_idx]
            if er.get("error") or dr.get("error"):
                round_ok = False
                break
            if er.get("staging_salted_sha256") != gt_r.get("staging_salted_sha256"):
                failures.append(f"workload {wname} round[{r_idx}]: staging salted sha256 mismatch")
                round_ok = False
                break
            if dr.get("gen_salted_sha256") != gt_r.get("gen_salted_sha256"):
                failures.append(f"workload {wname} round[{r_idx}]: reconstructed salted sha256 mismatch")
                round_ok = False
                break
            if er.get("tr_alloc_calls", 0) < 1 or dr.get("gn_alloc_calls", 0) < 1:
                failures.append(f"workload {wname} round[{r_idx}]: allocate callback not invoked")
                round_ok = False
                break
            if wname == "mixed_unchanged_active" and er.get("none_count") != 6:
                failures.append(
                    f"workload {wname} round[{r_idx}]: expected 6 None entries for unchanged pieces, got {er.get('none_count')}"
                )
                round_ok = False
                break
            wb = int(er.get("wire_bytes", 0))
            if wb <= 0:
                failures.append(f"workload {wname} round[{r_idx}]: wire_bytes must be > 0, got {wb}")
                round_ok = False
                break
            if r_idx > 0:
                ent = float(gt_r["entropy_floor_bytes"])
                t_tot = float(er["t_enc_s"]) + float(dr["t_dec_s"])
                if not (math.isfinite(t_tot) and t_tot > 0):
                    failures.append(f"workload {wname} round[{r_idx}]: invalid parent timing {t_tot}")
                    round_ok = False
                    break
                t_cand_list.append(t_tot)
                wire_bytes_list.append(wb)
                entropy_list.append(ent)
                changes_list.append(int(gt_r["total_changes"]))
                wire_eff_list.append(min(1.0, max(0.0, ent / wb)))

        if not round_ok or len(t_cand_list) != N_ROUNDS - 1:
            continue

        t_ref_pre = float(bw["t_ref_scan_s"])
        t_ref_post = float(post_probe_s.get(wname, t_ref_pre))
        t_ref = 0.5 * (t_ref_pre + t_ref_post)
        t_cand = _median(t_cand_list)
        wire_eff = _median(wire_eff_list)
        speed_eff = min(1.0, max(0.0, t_ref / t_cand))
        score_w = round(math.sqrt(wire_eff * speed_eff), 6)
        scores.append(score_w)
        rubric_workloads[wname] = score_w

        med_wb = int(sorted(wire_bytes_list)[len(wire_bytes_list) // 2])
        med_ent = _median(entropy_list)
        med_chg = max(int(sorted(changes_list)[len(changes_list) // 2]), 1)
        w_summary[wname] = {
            "wire_bytes": med_wb,
            "entropy_floor_bytes": round(med_ent, 2),
            "bytes_per_change": round(med_wb / med_chg, 3),
            "wire_eff": round(wire_eff, 6),
            "t_ref_pre_ms": round(t_ref_pre * 1000.0, 3),
            "t_ref_post_ms": round(t_ref_post * 1000.0, 3),
            "t_ref_scan_ms": round(t_ref * 1000.0, 3),
            "t_cand_ms": round(t_cand * 1000.0, 3),
            "speed_eff": round(speed_eff, 6),
            "score": score_w,
            "drift_ratio": round(max(t_ref_pre, t_ref_post) / max(1e-9, min(t_ref_pre, t_ref_post)), 3),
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

    # Strictly independent cryptographic seeds for old_raw vs delta mutations!
    old_seed = secrets.randbits(48)
    delta_seed = secrets.randbits(48)
    corr_salt = secrets.token_hex(16)
    round_old_seeds = {
        wname: [secrets.randbits(48) for _ in range(N_ROUNDS)]
        for wname in WORKLOAD_NAMES
    }
    round_delta_seeds = {
        wname: [secrets.randbits(48) for _ in range(N_ROUNDS)]
        for wname in WORKLOAD_NAMES
    }
    round_salts = {
        wname: [secrets.token_hex(16) for _ in range(N_ROUNDS)]
        for wname in WORKLOAD_NAMES
    }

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
                            "old_seed": old_seed,
                            "delta_seed": delta_seed,
                            "correctness_salt": corr_salt,
                            "round_old_seeds": round_old_seeds,
                            "round_delta_seeds": round_delta_seeds,
                            "round_salts": round_salts,
                        },
                        python_bin=args.python,
                        timeout_sec=240,
                        extra_env=worker_env,
                        required_keys=("run_nonce", "phase", "workloads", "correctness_gt"),
                    )

                    # Phases 2–4: strictly separated candidate encode -> scratch -> decode workers
                    pipe_failures, scratch_obs, bench_enc, bench_dec = _run_split_candidate_pipeline(
                        args,
                        tmp_dir,
                        cand_snap,
                        worker_env,
                        old_seed,
                        delta_seed,
                        corr_salt,
                        round_old_seeds,
                        round_delta_seeds,
                        round_salts,
                        base_run["observations"],
                    )

                    # Phase 5: post-run baseline CPU drift probe (retry once on transient spike > 1.75x)
                    post_probe_s: dict[str, float] = {}
                    if not pipe_failures:
                        base_ws = base_run["observations"].get("workloads", {})
                        for _attempt in range(2):
                            probe_run = verifier_pipe.run_unprivileged_observation_worker_pipe(
                                args.worker,
                                base_snap,
                                {
                                    "phase": "baseline_probe",
                                    "snapshot_dir": str(base_snap),
                                    "round_old_seeds": round_old_seeds,
                                    "round_delta_seeds": round_delta_seeds,
                                },
                                python_bin=args.python,
                                timeout_sec=120,
                                extra_env=worker_env,
                                required_keys=("run_nonce", "phase", "t_ref_scan_post_s"),
                            )
                            post_probe_s = probe_run["observations"].get("t_ref_scan_post_s", {})
                            max_drift = max(
                                (
                                    max(float(base_ws[w]["t_ref_scan_s"]), float(post_probe_s.get(w, base_ws[w]["t_ref_scan_s"])))
                                    / max(1e-9, min(float(base_ws[w]["t_ref_scan_s"]), float(post_probe_s.get(w, base_ws[w]["t_ref_scan_s"]))))
                                    for w in WORKLOAD_NAMES
                                    if w in base_ws
                                ),
                                default=1.0,
                            )
                            if max_drift <= 1.75:
                                break

                    score, rubric, failures, w_summary = _score_benchmarks(
                        base_run["observations"],
                        post_probe_s,
                        bench_enc,
                        bench_dec,
                        pipe_failures,
                    )
                    report["workloads"] = w_summary
                    report["hard_gate_failures"] = failures
                    report["status"] = "ok" if not failures else "hard_gate_failed"
                    report["bounded_scratch"] = scratch_obs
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
    print(f"[grade] status={report['status']} reward={report['reward']:.6f}")
    if report.get("bounded_scratch"):
        bs = report["bounded_scratch"]
        print(
            f"[grade] bounded_scratch: nbytes={bs.get('staging_nbytes')} "
            f"alloc={bs.get('alloc_bytes')} max_temp={bs.get('max_single_temp_bytes')} "
            f"rss_before={bs.get('rss_before_bytes')} peak_rss={bs.get('peak_rss_bytes')} "
            f"rss_delta={bs.get('peak_rss_delta_bytes')} landlock={bs.get('landlock')}"
        )
    for wn, info in report.get("workloads", {}).items():
        print(
            f"  {wn:26s} wire={info.get('wire_bytes'):8d} eff={info.get('wire_eff'):.4f} "
            f"t_ref={info.get('t_ref_scan_ms'):.2f}ms t_cand={info.get('t_cand_ms'):.2f}ms "
            f"spd={info.get('speed_eff'):.4f} score={info.get('score'):.4f} drift={info.get('drift_ratio')}"
        )
    if report.get("hard_gate_failures"):
        print("[grade] hard_gate_failures:")
        for msg in report["hard_gate_failures"]:
            print(f"  - {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
