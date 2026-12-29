#!/usr/bin/env python3
"""Unprivileged observation worker for verl-coupled-seqpack-cp-memory-balancing.

Runs inside an isolated setpriv process (uid=65534) launched by trusted parent
grade.py over O_CLOEXEC JSONL pipes. Saves trusted references to torch,
tensordict, hashlib, time.perf_counter, and tensor helpers BEFORE importing
candidate verl code. Never writes reward files or computes scores; only emits
raw observations (partitions, micro-batch index lists, pre/post restore digests,
probe results, and wall-clock planning latencies) for trusted-parent grading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Save trusted stdlib & tensor references BEFORE importing candidate verl code.
_ORIG_PERF_COUNTER = time.perf_counter
_ORIG_SHA256 = hashlib.sha256
_ORIG_JSON_DUMPS = json.dumps
_ORIG_OS_WRITE = os.write


def _write_pipe(fd: int, payload: dict[str, Any]) -> None:
    data = (_ORIG_JSON_DUMPS(payload, ensure_ascii=False) + "\n").encode("utf-8")
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = _ORIG_OS_WRITE(fd, view[sent:])
        if n <= 0:
            raise RuntimeError("short write to verifier output pipe")
        sent += n


def _tensor_digest(t: Any) -> str:
    arr = t.detach().contiguous().cpu()
    raw = arr.numpy().tobytes()
    h = _ORIG_SHA256()
    h.update(str(tuple(arr.shape)).encode("ascii"))
    h.update(b":")
    h.update(str(arr.dtype).encode("ascii"))
    h.update(b":")
    h.update(raw)
    return h.hexdigest()


def _make_batch(torch_mod: Any, TensorDictCls: Any, seqlens: list[int], seed: int, max_pad: int | None = None) -> Any:
    gen = torch_mod.Generator(device="cpu").manual_seed(seed)
    bsz = len(seqlens)
    width = max(seqlens) if max_pad is None else max(max_pad, max(seqlens))
    input_ids = torch_mod.randint(1, 32000, (bsz, width), generator=gen, dtype=torch_mod.long)
    attention_mask = torch_mod.zeros((bsz, width), dtype=torch_mod.long)
    for i, L in enumerate(seqlens):
        attention_mask[i, :L] = 1
    weights = torch_mod.rand((bsz, width), generator=gen, dtype=torch_mod.float32)
    return TensorDictCls(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_weights": weights,
        },
        batch_size=[bsz],
    )


def _check_idx_bijection(idx_lists: Any, n: int, label: str) -> list[list[int]]:
    if not isinstance(idx_lists, (list, tuple)) or len(idx_lists) == 0:
        raise ValueError(f"{label}: expected non-empty list of lists")
    out: list[list[int]] = []
    seen: list[int] = []
    for part in idx_lists:
        if not isinstance(part, (list, tuple)) or len(part) == 0:
            raise ValueError(f"{label}: empty or invalid partition")
        p_int: list[int] = []
        for idx in part:
            if type(idx) is not int:
                raise ValueError(f"{label}: non-int index {idx!r}")
            p_int.append(idx)
            seen.append(idx)
        out.append(p_int)
    if len(seen) != n or set(seen) != set(range(n)):
        raise ValueError(f"{label}: index list is not a bijection over 0..{n-1}")
    return out


def _run_contract_probes(sb: Any, torch_mod: Any, TensorDictCls: Any) -> dict[str, Any]:
    """Run upstream seqlen_balancing.py API & invariant contract probes."""
    errors: list[str] = []

    def check(name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    # 1. calculate_workload: positive, strictly monotone, tensor shape preserved
    def _p_calc_workload() -> None:
        t = torch_mod.tensor([64, 256, 1024, 4096], dtype=torch_mod.long)
        w = sb.calculate_workload(t)
        assert isinstance(w, torch_mod.Tensor), "must return Tensor"
        assert tuple(w.shape) == (4,), f"bad shape {tuple(w.shape)}"
        vals = w.tolist()
        assert all(v > 0 for v in vals), f"non-positive workloads {vals}"
        assert vals[0] < vals[1] < vals[2] < vals[3], f"not strictly increasing {vals}"

    # 2. karmarkar_karp: exact bijection, k partitions, equal_size=True/False
    def _p_kk() -> None:
        xs = [10, 20, 30, 40, 50, 60, 70, 80]
        p_eq = _check_idx_bijection(sb.karmarkar_karp(xs, 4, equal_size=True), len(xs), "kk_eq")
        assert len(p_eq) == 4 and all(len(p) == 2 for p in p_eq)
        sums = [sum(xs[i] for i in p) for p in p_eq]
        assert max(sums) - min(sums) == 0, f"kk_eq should achieve exact balance, got {sums}"
        p_un = _check_idx_bijection(sb.karmarkar_karp([100, 50, 50], 2, equal_size=False), 3, "kk_un")
        assert len(p_un) == 2
        sums_u = [sum([100, 50, 50][i] for i in p) for p in p_un]
        assert max(sums_u) == 100, f"kk_un expected max 100, got {sums_u}"

    # 3. get_seqlen_balanced_partitions: k=1, uniform, equal_size=True/False, sorted inner lists
    def _p_get_partitions() -> None:
        p1 = _check_idx_bijection(sb.get_seqlen_balanced_partitions([128, 256, 512], 1, False), 3, "gsp_k1")
        assert len(p1) == 1 and p1[0] == [0, 1, 2]
        pu = _check_idx_bijection(sb.get_seqlen_balanced_partitions([256] * 8, 4, True), 8, "gsp_uni")
        assert len(pu) == 4 and all(len(p) == 2 for p in pu)
        p_eq = _check_idx_bijection(
            sb.get_seqlen_balanced_partitions([128, 256, 512, 1024, 2048, 4096], 3, True), 6, "gsp_eq"
        )
        assert len(p_eq) == 3 and all(len(p) == 2 for p in p_eq)
        assert all(p == sorted(p) for p in p_eq), "inner partitions must be sorted"
        p_ne = _check_idx_bijection(
            sb.get_seqlen_balanced_partitions([128, 256, 512, 1024, 4096], 2, False), 5, "gsp_ne"
        )
        assert len(p_ne) == 2 and all(p == sorted(p) for p in p_ne)

    # 4. get_reverse_idx and restore_dynamic_batch
    def _p_reverse_restore() -> None:
        perm = [3, 0, 4, 1, 2]
        inv = sb.get_reverse_idx(perm)
        for i, j in enumerate(perm):
            assert inv[j] == i
        t = torch_mod.arange(15).reshape(5, 3)
        idx_lists = [[3, 1], [4, 0, 2]]
        flat = torch_mod.cat([t[p] for p in idx_lists], dim=0)
        restored = sb.restore_dynamic_batch(flat, idx_lists)
        assert torch_mod.equal(restored, t)

    # 5. rearrange_micro_batches: lossless restore, max_token_len, min_num_micro_batch, num_batches_divided_by
    def _p_rearrange_basic() -> None:
        lens = [10, 80, 25, 95, 40, 12, 60, 35, 70, 18, 50, 88]
        batch = _make_batch(torch_mod, TensorDictCls, lens, seed=777)
        pre_dig = {k: _tensor_digest(batch[k]) for k in ("input_ids", "attention_mask", "token_weights")}
        mbs, idxs = sb.rearrange_micro_batches(batch, max_token_len=150, min_num_micro_batch=5, num_batches_divided_by=2)
        idxs_clean = _check_idx_bijection(idxs, len(lens), "rmb_basic")
        assert len(mbs) == len(idxs_clean)
        assert len(mbs) >= 5 and len(mbs) % 2 == 0, f"bad count {len(mbs)}"
        for mb, p in zip(mbs, idxs_clean):
            tok = int(mb["attention_mask"].sum().item())
            assert tok <= 150, f"exceeded max_token_len: {tok} > 150"
            assert int(mb["attention_mask"].shape[0]) == len(p)
        flat_ids = torch_mod.cat([mb["input_ids"] for mb in mbs], dim=0)
        flat_mask = torch_mod.cat([mb["attention_mask"] for mb in mbs], dim=0)
        flat_wt = torch_mod.cat([mb["token_weights"] for mb in mbs], dim=0)
        assert _tensor_digest(sb.restore_dynamic_batch(flat_ids, idxs_clean)) == pre_dig["input_ids"]
        assert _tensor_digest(sb.restore_dynamic_batch(flat_mask, idxs_clean)) == pre_dig["attention_mask"]
        assert _tensor_digest(sb.restore_dynamic_batch(flat_wt, idxs_clean)) == pre_dig["token_weights"]

    # 6. rearrange_micro_batches with force_group_size=2
    def _p_rearrange_grouped() -> None:
        lens = [20, 30, 80, 70, 15, 25, 60, 40]
        batch = _make_batch(torch_mod, TensorDictCls, lens, seed=888)
        mbs, idxs = sb.rearrange_micro_batches(batch, max_token_len=160, force_group_size=2)
        idxs_clean = _check_idx_bijection(idxs, len(lens), "rmb_grp")
        assert len(mbs) == len(idxs_clean)
        for mb, p in zip(mbs, idxs_clean):
            assert int(mb["attention_mask"].sum().item()) <= 160
            # Consecutive pairs (2g, 2g+1) must stay together
            pset = set(p)
            for g in range(0, len(lens), 2):
                in_g = (g in pset) + ((g + 1) in pset)
                assert in_g in (0, 2), f"force_group_size=2 split group ({g}, {g+1})"

    # 7. rearrange_micro_batches tight uniform edge case (upstream test_micro_batches_respect_max_token_len)
    def _p_rearrange_tight() -> None:
        batch = _make_batch(torch_mod, TensorDictCls, [7] * 8, seed=999)
        mbs, idxs = sb.rearrange_micro_batches(batch, max_token_len=8)
        assert len(mbs) == 8
        assert all(int(mb["attention_mask"].sum().item()) <= 8 for mb in mbs)
        _check_idx_bijection(idxs, 8, "rmb_tight")

    # 8. get_group_balanced_partitions: single-sample, multi-sample, equal group count per rank
    def _p_group_balanced() -> None:
        seqlen_list = [100, 100, 200, 200, 150, 150, 50, 50, 300, 300, 250, 250, 180, 180, 120, 120]
        uid_list = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
        parts = _check_idx_bijection(sb.get_group_balanced_partitions(seqlen_list, uid_list, k_partitions=4), 16, "gbp_4")
        assert len(parts) == 4
        for p in parts:
            uids = {uid_list[i] for i in p}
            assert len(uids) == 2, f"expected 2 groups per rank, got {uids}"
            for u in uids:
                expected = [i for i, uu in enumerate(uid_list) if uu == u]
                assert all(i in p for i in expected), f"uid {u} split across partitions"
        parts1 = _check_idx_bijection(
            sb.get_group_balanced_partitions([100, 200, 150, 50, 300, 250], [0, 1, 2, 3, 4, 5], k_partitions=2),
            6,
            "gbp_1",
        )
        assert len(parts1) == 2 and all(len(p) == 3 for p in parts1)

    check("calculate_workload", _p_calc_workload)
    check("karmarkar_karp", _p_kk)
    check("get_seqlen_balanced_partitions", _p_get_partitions)
    check("reverse_and_restore", _p_reverse_restore)
    check("rearrange_micro_batches_basic", _p_rearrange_basic)
    check("rearrange_micro_batches_grouped", _p_rearrange_grouped)
    check("rearrange_micro_batches_tight", _p_rearrange_tight)
    check("get_group_balanced_partitions", _p_group_balanced)

    return {"ok": len(errors) == 0, "errors": errors}


def _run_workloads(sb: Any, torch_mod: Any, TensorDictCls: Any, workloads: list[dict[str, Any]], run_seed: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    # Warmup call so lazy init doesn't distort planning latency measurements.
    wb = _make_batch(torch_mod, TensorDictCls, [256, 512, 1024, 256], seed=run_seed ^ 0x55AA)
    _ = sb.get_seqlen_balanced_partitions([256, 512, 1024, 256], 2, False)
    _ = sb.rearrange_micro_batches(wb, max_token_len=2048)

    for w_idx, wl in enumerate(workloads):
        name = str(wl["name"])
        seqlens = [int(x) for x in wl["seqlens"]]
        dp_world_size = int(wl["dp_world_size"])
        equal_size = bool(wl["equal_size"])
        max_token_len = int(wl["max_token_len"])
        min_num_micro_batch = int(wl["min_num_micro_batch"]) if wl.get("min_num_micro_batch") is not None else None
        num_batches_divided_by = int(wl["num_batches_divided_by"]) if wl.get("num_batches_divided_by") is not None else None
        uid_list = list(wl["uid_list"]) if wl.get("uid_list") is not None else None
        use_groups = uid_list is not None

        # Pre-build real TensorDicts outside timing window? Actually we partition first, then build per-rank TensorDicts,
        # and time ONLY the Phase A + Phase B planner calls (excluding TensorDict construction/hashing).
        t0 = _ORIG_PERF_COUNTER()
        if use_groups:
            dp_parts_raw = sb.get_group_balanced_partitions(seqlens, uid_list, k_partitions=dp_world_size)
        else:
            dp_parts_raw = sb.get_seqlen_balanced_partitions(seqlens, dp_world_size, equal_size=equal_size)
        t_a = _ORIG_PERF_COUNTER() - t0

        dp_parts: list[list[int]] = []
        for p in dp_parts_raw:
            dp_parts.append([int(x) if type(x) is int else -1 for x in p])

        rank_batches = []
        rank_pre_digests: list[dict[str, str]] = []
        for r, p in enumerate(dp_parts):
            if not p or any(idx < 0 or idx >= len(seqlens) for idx in p):
                rank_batches.append(None)
                rank_pre_digests.append({})
                continue
            r_lens = [seqlens[idx] for idx in p]
            b = _make_batch(torch_mod, TensorDictCls, r_lens, seed=(run_seed + 1000 * w_idx + 17 * r))
            rank_batches.append(b)
            rank_pre_digests.append({k: _tensor_digest(b[k]) for k in ("input_ids", "attention_mask", "token_weights")})

        rank_mbs: list[list[list[int]]] = []
        rank_restore_ok: list[bool] = []
        rank_post_digests: list[dict[str, str]] = []
        rank_mb_token_sums: list[list[int]] = []
        t_b = 0.0

        for r, b in enumerate(rank_batches):
            if b is None:
                rank_mbs.append([])
                rank_restore_ok.append(False)
                rank_post_digests.append({})
                rank_mb_token_sums.append([])
                continue
            tb0 = _ORIG_PERF_COUNTER()
            mbs, idxs_raw = sb.rearrange_micro_batches(
                b,
                max_token_len=max_token_len,
                dp_group=None,
                num_batches_divided_by=num_batches_divided_by,
                same_micro_num_in_dp=True,
                min_num_micro_batch=min_num_micro_batch,
                use_dynamic_bsz_balance=True,
            )
            t_b += _ORIG_PERF_COUNTER() - tb0

            idxs: list[list[int]] = []
            for part in idxs_raw:
                idxs.append([int(x) if type(x) is int else -1 for x in part])
            rank_mbs.append(idxs)

            tok_sums = [int(mb["attention_mask"].sum().item()) for mb in mbs]
            rank_mb_token_sums.append(tok_sums)

            try:
                flat_ids = torch_mod.cat([mb["input_ids"] for mb in mbs], dim=0)
                flat_mask = torch_mod.cat([mb["attention_mask"] for mb in mbs], dim=0)
                flat_wt = torch_mod.cat([mb["token_weights"] for mb in mbs], dim=0)
                r_ids = sb.restore_dynamic_batch(flat_ids, idxs)
                r_mask = sb.restore_dynamic_batch(flat_mask, idxs)
                r_wt = sb.restore_dynamic_batch(flat_wt, idxs)
                post = {
                    "input_ids": _tensor_digest(r_ids),
                    "attention_mask": _tensor_digest(r_mask),
                    "token_weights": _tensor_digest(r_wt),
                }
                rank_post_digests.append(post)
                rank_restore_ok.append(post == rank_pre_digests[r] and len(mbs) == len(idxs))
            except Exception:
                rank_post_digests.append({})
                rank_restore_ok.append(False)

        results.append(
            {
                "name": name,
                "dp_parts": dp_parts,
                "rank_mbs": rank_mbs,
                "rank_mb_token_sums": rank_mb_token_sums,
                "rank_restore_ok": rank_restore_ok,
                "rank_pre_digests": rank_pre_digests,
                "rank_post_digests": rank_post_digests,
                "latency_ms": (t_a + t_b) * 1000.0,
                "latency_a_ms": t_a * 1000.0,
                "latency_b_ms": t_b * 1000.0,
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-fd", type=int, default=None)
    args = parser.parse_args()

    out_fd = args.output_fd
    if out_fd is None:
        env_fd = os.environ.get("VERIFIER_OUTPUT_FD")
        if env_fd is None:
            raise RuntimeError("missing --output-fd / VERIFIER_OUTPUT_FD")
        out_fd = int(env_fd)

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    run_nonce = payload.get("run_nonce")
    snapshot_dir = str(payload["snapshot_dir"])
    workloads = list(payload["workloads"])
    run_seed = int(payload["run_seed"])
    mode = str(payload["mode"])

    # Pre-import torch and tensordict BEFORE putting candidate snapshot on sys.path.
    import torch
    from tensordict import TensorDict

    sys.path.insert(0, snapshot_dir)
    import verl.utils.tensor.seqlen_balancing as sb

    probes = _run_contract_probes(sb, torch, TensorDict)
    workload_results: list[dict[str, Any]] = []
    if probes["ok"]:
        workload_results = _run_workloads(sb, torch, TensorDict, workloads, run_seed)

    result = {
        "run_nonce": run_nonce,
        "mode": mode,
        "probes": probes,
        "workloads": workload_results,
    }
    _write_pipe(out_fd, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
