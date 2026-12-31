#!/usr/bin/env python3
"""Unprivileged UID 65534 worker for `_moe_C.moe_permute` correctness and perf-server.

All correctness grading, timing authority, and reward publication live strictly
in the trusted root parent (`grade.py`). This worker:
  * Loads ONLY the root-frozen 0444 staged native artifact (re-verifying SHA-256).
  * In `--stage correctness`: executes all 40 correctness cases and writes exact
    output digests over the root-owned inherited `--result-fd` pipe.
  * In `--stage perf-server`: responds synchronously over `--cmd-fd` / `--ack-fd`
    pipes (`prepare`, `arm`, `run`, `verify_repeat`, `quit`), calling
    `torch.cuda.synchronize()` before sending `done`. It NEVER measures or
    reports timing numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import stat as _stat
import sys

# Capture private OS I/O and JSON helpers before loading the staged candidate native library.
_OS_READ = os.read
_OS_WRITE = os.write
_OS_CLOSE = os.close
_JSON_LOADS = json.loads
_JSON_DUMPS = json.dumps

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import trusted_expected  # noqa: E402
import trusted_partition  # noqa: E402
import trusted_high_experts  # noqa: E402

import torch  # noqa: E402

_TORCH_CUDA_SYNC = torch.cuda.synchronize

CALL_COUNTS = {"check_case": 0}
CASE_DIGESTS: dict[str, str] = {}

N_EXPERT = 64
TOPK = 6
HIDDEN = 2048
ALIGN = 128
CORRECTNESS_TOKENS = (1, 32, 128, 512, 1000, 1024, 2048, 3000, 4096)


def assert_privilege_dropped() -> int:
    """Fail closed unless this worker really runs as the expected unprivileged uid."""
    expect = os.environ.get("MOE_EXPECT_UID")
    actual = os.getuid()
    assert expect is not None, "MOE_EXPECT_UID not supplied by the trusted scorer"
    assert actual == int(expect), (
        f"worker uid not dropped: running as {actual}, expected {expect}"
    )
    assert actual != 0, "worker must not run as root"
    return actual


def load_staged_native() -> tuple[pathlib.Path, str]:
    """Load ONLY the root-frozen staged artifact after re-verifying its SHA-256."""
    staged = os.environ.get("MOE_STAGED_NATIVE")
    expected = os.environ.get("MOE_STAGED_SHA256")
    assert staged, "MOE_STAGED_NATIVE not provided by the trusted scorer"
    assert expected, "MOE_STAGED_SHA256 not provided by the trusted scorer"
    native = pathlib.Path(staged)
    st = os.lstat(native)
    assert not _stat.S_ISLNK(st.st_mode), f"staged artifact is a symlink: {native}"
    assert _stat.S_ISREG(st.st_mode), f"staged artifact not a regular file: {native}"
    actual = hashlib.sha256(native.read_bytes()).hexdigest()
    assert actual == expected, f"staged digest mismatch {actual} != {expected}"
    torch.ops.load_library(str(native))
    assert torch.ops._moe_C.moe_permute_unpermute_supported()
    return native, actual


def make_inputs(
    n_token: int, *, full_bytes: bool = False, seed: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed((32892 + n_token) if seed is None else int(seed))
    hidden = torch.empty(
        (n_token, HIDDEN), device="cuda", dtype=torch.float8_e4m3fn
    )
    hidden.view(torch.uint8).random_(0, 256 if full_bytes else 127)
    if full_bytes:
        hidden.view(torch.uint8)[0, :256] = torch.arange(256, device="cuda").to(torch.uint8)
    token = torch.arange(n_token, device="cuda", dtype=torch.int64)[:, None]
    rank = torch.arange(TOPK, device="cuda", dtype=torch.int64)[None, :]
    topk_ids = ((token * 17 + rank * 7) % N_EXPERT).to(torch.int32)
    token_expert_indices = torch.arange(
        n_token * TOPK, device="cuda", dtype=torch.int32
    ).reshape(n_token, TOPK)
    return hidden, topk_ids, token_expert_indices


def allocate_outputs(
    n_token: int, hidden: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = (
        (n_token * TOPK + N_EXPERT * (ALIGN - 1) + ALIGN - 1) // ALIGN * ALIGN
    )
    return (
        torch.empty((rows, HIDDEN), device="cuda", dtype=hidden.dtype),
        torch.empty(N_EXPERT + 1, device="cuda", dtype=torch.int64),
        torch.empty((n_token, TOPK), device="cuda", dtype=torch.int32),
        torch.full((rows,), n_token * TOPK, device="cuda", dtype=torch.int32),
        torch.full((rows,), -1, device="cuda", dtype=torch.int32),
    )


def call_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    align_block_size: int | None,
) -> None:
    torch.ops._moe_C.moe_permute(
        hidden,
        topk_ids,
        token_expert_indices,
        None,
        N_EXPERT,
        N_EXPERT,
        TOPK,
        align_block_size,
        *outputs,
    )


def _offsets_digest(n_token: int, aligned: bool, offsets: torch.Tensor) -> str:
    return hashlib.sha256(
        b"|".join([
            f"{n_token}:{aligned}".encode(),
            offsets.cpu().numpy().tobytes(),
            f"inv_shape={n_token}x{TOPK}:int32".encode(),
        ])
    ).hexdigest()


def check_case(n_token: int, align_block_size: int | None) -> str:
    aligned = align_block_size is not None
    hidden, topk_ids, token_expert_indices = make_inputs(n_token, full_bytes=True)
    outputs = allocate_outputs(n_token, hidden)
    permuted, offsets, inverse, permuted_idx, m_indices = outputs
    call_op(hidden, topk_ids, token_expert_indices, outputs, align_block_size)
    _TORCH_CUDA_SYNC()

    assert offsets.shape == (N_EXPERT + 1,)
    assert inverse.shape == (n_token, TOPK)
    assert offsets.dtype == torch.int64
    assert inverse.dtype == torch.int32
    assert permuted_idx.dtype == torch.int32
    assert permuted.dtype == hidden.dtype
    for tensor in (permuted, offsets, inverse, permuted_idx, m_indices):
        assert tensor.is_cuda and tensor.is_contiguous()

    flat_ids = topk_ids.flatten().to(torch.int64)
    counts = torch.bincount(flat_ids, minlength=N_EXPERT)
    windows = ((counts + ALIGN - 1) // ALIGN) * ALIGN if aligned else counts
    expected_offsets = torch.cat(
        [
            torch.zeros(1, device="cuda", dtype=torch.int64),
            torch.cumsum(windows, dim=0),
        ]
    )
    torch.testing.assert_close(offsets, expected_offsets, atol=0, rtol=0)
    CALL_COUNTS["check_case"] += 1
    case_digest = _offsets_digest(n_token, aligned, offsets)
    CASE_DIGESTS[f"{n_token}:{'aligned' if aligned else 'unaligned'}"] = case_digest

    original = torch.arange(n_token * TOPK, device="cuda", dtype=torch.int64)
    destinations = inverse.flatten().to(torch.int64)
    assert int(destinations.unique().numel()) == n_token * TOPK
    routed_expert = flat_ids
    assert bool(torch.all(destinations >= offsets[routed_expert]))
    assert bool(torch.all(destinations < offsets[routed_expert] + counts[routed_expert]))
    torch.testing.assert_close(
        permuted_idx[destinations].to(torch.int64), original, atol=0, rtol=0
    )

    source_rows = original // TOPK
    torch.testing.assert_close(
        permuted[destinations].view(torch.uint8),
        hidden[source_rows].view(torch.uint8),
        atol=0,
        rtol=0,
    )

    if aligned:
        for expert in range(N_EXPERT):
            start = int(offsets[expert])
            end = int(offsets[expert + 1])
            if end > start:
                assert bool(torch.all(m_indices[start:end] == expert))
        tail = int(offsets[-1])
        if tail < m_indices.numel():
            assert bool(torch.all(m_indices[tail:] == -1))
    return case_digest


def check_expert_boundary(experts: int, align: int | None) -> None:
    n, h, k = 7, 128, 2
    x = torch.arange(n * h, device="cuda", dtype=torch.float32).reshape(n, h).half()
    ids = ((torch.arange(n * k, device="cuda") * 17 + 7) % experts).reshape(n, k).int()
    src = torch.arange(n * k, device="cuda", dtype=torch.int32).reshape(n, k)
    cap = n * k + (experts * (align - 1) if align else 0)
    out = torch.full((cap, h), -33, device="cuda", dtype=x.dtype)
    offsets = torch.full((experts + 1,), -31, device="cuda", dtype=torch.int64)
    inverse = torch.full_like(ids, -29)
    forward = torch.full((cap,), -27, device="cuda", dtype=torch.int32)
    mids = torch.full((cap,), -25, device="cuda", dtype=torch.int32)
    torch.ops._moe_C.moe_permute(
        x, ids, src, None, experts, experts, k, align,
        out, offsets, inverse, forward, mids,
    )
    _TORCH_CUDA_SYNC()
    expected = torch.full((cap, h), -33, dtype=x.dtype)
    ef = torch.full((cap,), -27, dtype=torch.int32)
    ei = torch.full((n, k), -29, dtype=torch.int32)
    em = torch.full((cap,), -25, dtype=torch.int32)
    routes = ids.cpu().flatten().tolist()
    xi = x.cpu()
    eo, cursor = [0], 0
    for expert in range(experts):
        positions = [j for j, routed in enumerate(routes) if routed == expert]
        for j, source in enumerate(positions):
            expected[cursor + j] = xi[source // k]
            ef[cursor + j] = source
            ei[source // k, source % k] = cursor + j
        width = ((len(positions) + align - 1) // align) * align if align else len(positions)
        if align:
            em[cursor:cursor + width] = expert
        cursor += width
        eo.append(cursor)
    actual = [v.cpu() for v in (out, offsets, inverse, forward, mids)]
    wanted = [expected, torch.tensor(eo, dtype=torch.int64), ei, ef, em]
    valid_rows = ei.flatten().to(torch.int64)
    torch.testing.assert_close(
        actual[0][valid_rows].view(torch.uint8),
        expected[valid_rows].view(torch.uint8), atol=0, rtol=0,
    )
    for index in (1, 2, 3):
        assert torch.equal(actual[index], wanted[index]), (experts, align, index)
    if align:
        assert torch.equal(actual[4], em), (experts, align, "m_indices")
    key = f"experts={experts}:{'aligned' if align else 'unaligned'}"
    observed = [actual[0][valid_rows], *actual[1:4]]
    if align:
        observed.append(actual[4])
    CASE_DIGESTS[key] = hashlib.sha256(b"|".join(
        [key.encode()] + [v.numpy().tobytes() for v in observed]
    )).hexdigest()
    CALL_COUNTS["check_case"] += 1


def check_partition(name: str, aligned: bool) -> None:
    ref = trusted_partition
    n, k, h = ref.TOKENS, ref.TOPK, ref.HIDDEN
    cap = ref.capacity(aligned)
    raw = torch.tensor(list(ref.payload_bytes()), dtype=torch.uint8, device="cuda").reshape(n, h)
    hidden = raw.view(torch.float8_e4m3fn)
    routes = ref.routes_for(name)
    ids = torch.tensor(routes, dtype=torch.int32, device="cuda").reshape(n, k)
    src = torch.arange(n * k, dtype=torch.int32, device="cuda").reshape(n, k)
    mapping = torch.tensor(ref.EXPERT_MAP, dtype=torch.int32, device="cuda")
    payload = torch.full((cap, h), 0xA5, dtype=torch.uint8, device="cuda").view(hidden.dtype)
    offsets = torch.full((ref.LOCAL_EXPERTS + 1,), -31, dtype=torch.int64, device="cuda")
    inverse = torch.full_like(src, -29)
    forward = torch.full((cap,), n * k, dtype=torch.int32, device="cuda")
    mids = torch.full_like(forward, -1)
    torch.ops._moe_C.moe_permute(
        hidden, ids, src, mapping, ref.EXPERTS, ref.LOCAL_EXPERTS, k,
        ref.ALIGN if aligned else None, payload, offsets, inverse, forward, mids,
    )
    _TORCH_CUDA_SYNC()
    assert ids.cpu().flatten().tolist() == routes, "routing input modified"
    assert mapping.cpu().tolist() == list(ref.EXPERT_MAP), "expert map modified"
    digest = ref.validate_partition_outputs(
        name, aligned, payload.view(torch.uint8).cpu().numpy().tobytes(),
        offsets.cpu().tolist(), inverse.cpu().flatten().tolist(),
        forward.cpu().tolist(), mids.cpu().tolist(),
    )
    CASE_DIGESTS[ref.case_key(name, aligned)] = digest
    CALL_COUNTS["check_case"] += 1


def check_high_expert_routes(experts: int, aligned: bool) -> None:
    ref = trusted_high_experts
    n, k, h = ref.TOKENS, ref.TOPK, ref.HIDDEN
    cap = ref.capacity(experts, aligned)
    raw = torch.tensor(list(ref.payload_bytes()), dtype=torch.uint8,
                       device="cuda").reshape(n, ref.ROW_BYTES)
    hidden = raw.view(torch.float16)
    routes = ref.routes_for(experts)
    ids = torch.tensor(routes, dtype=torch.int32, device="cuda").reshape(n, k)
    src = torch.arange(n * k, dtype=torch.int32, device="cuda").reshape(n, k)
    payload = torch.full((cap, h), -33, dtype=hidden.dtype, device="cuda")
    offsets = torch.full((experts + 1,), -31, dtype=torch.int64, device="cuda")
    inverse = torch.full_like(src, -29)
    forward = torch.full((cap,), n * k, dtype=torch.int32, device="cuda")
    mids = torch.full_like(forward, -1)
    torch.ops._moe_C.moe_permute(
        hidden, ids, src, None, experts, experts, k,
        ref.ALIGN if aligned else None, payload, offsets, inverse, forward, mids,
    )
    _TORCH_CUDA_SYNC()
    assert ids.cpu().flatten().tolist() == routes, "routing input modified"
    assert hidden.view(torch.uint8).cpu().numpy().tobytes() == ref.payload_bytes()
    CASE_DIGESTS[ref.case_key(experts, aligned)] = ref.validate_outputs(
        experts, aligned, payload.view(torch.uint8).cpu().numpy().tobytes(),
        offsets.cpu().tolist(), inverse.cpu().flatten().tolist(),
        forward.cpu().tolist(), mids.cpu().tolist(),
    )
    CALL_COUNTS["check_case"] += 1


def _write_pipe(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = _OS_WRITE(fd, view[written:])
        if n <= 0:
            raise OSError("short write to pipe")
        written += n


def _serve_perf_loop(cmd_fd: int, ack_fd: int, ready_payload: dict) -> None:
    _write_pipe(ack_fd, (_JSON_DUMPS(ready_payload, separators=(",", ":")) + "\n").encode("utf-8"))
    buf = bytearray()
    prepared: dict[int, tuple] = {}

    def _read_cmd() -> dict:
        while True:
            nl = buf.find(b"\n")
            if nl != -1:
                line = bytes(buf[:nl]).decode("utf-8")
                del buf[: nl + 1]
                return _JSON_LOADS(line)
            chunk = _OS_READ(cmd_fd, 4096)
            if not chunk:
                return {"cmd": "quit"}
            buf.extend(chunk)

    while True:
        req = _read_cmd()
        cmd = req.get("cmd")
        nonce = req.get("nonce")
        if cmd == "quit":
            break
        if cmd == "prepare":
            n_token = int(req["n_token"])
            warmup = int(req["warmup"])
            payload_seed = int(req["payload_seed"])
            n_slots = int(req["n_slots"])
            assert n_slots >= 1, f"invalid n_slots={n_slots}"
            prepared.clear()
            torch.cuda.empty_cache()

            hidden_base, base_topk, token_expert_indices = make_inputs(
                n_token, seed=payload_seed
            )
            base_u8 = hidden_base.view(torch.uint8)
            hidden_slots: list[torch.Tensor] = []
            topk_slots: list[torch.Tensor] = []
            out_slots: list[tuple[torch.Tensor, ...]] = []
            for s in range(n_slots):
                slot_u8 = ((base_u8.to(torch.int16) + ((s * 29 + 7) & 0x7F)) & 0x7F).to(
                    torch.uint8
                ).contiguous()
                slot_hidden = slot_u8.view(torch.float8_e4m3fn)
                slot_topk = torch.remainder(
                    base_topk + ((s * 13) % N_EXPERT), N_EXPERT
                ).to(torch.int32).contiguous()
                hidden_slots.append(slot_hidden)
                topk_slots.append(slot_topk)
                out_slots.append(allocate_outputs(n_token, slot_hidden))
            del hidden_base, base_u8
            for w in range(warmup):
                idx = w % n_slots
                call_op(
                    hidden_slots[idx],
                    topk_slots[idx],
                    token_expert_indices,
                    out_slots[idx],
                    ALIGN,
                )
            _TORCH_CUDA_SYNC()
            prepared[n_token] = (
                base_topk,
                token_expert_indices,
                hidden_slots,
                topk_slots,
                out_slots,
            )
            _write_pipe(
                ack_fd,
                (_JSON_DUMPS({"event": "prepared", "nonce": nonce}, separators=(",", ":")) + "\n").encode("utf-8"),
            )
        elif cmd == "arm":
            n_token = int(req["n_token"])
            slot_specs = req["slots"]
            base_topk, _, hidden_slots, topk_slots, out_slots = prepared[n_token]
            n_slots = len(hidden_slots)
            assert len(slot_specs) == n_slots, (
                f"arm slot count mismatch: {len(slot_specs)} != {n_slots}"
            )
            stamp_rows = [list(bytes.fromhex(spec["stamp_hex"])) for spec in slot_specs]
            stamps_gpu = torch.tensor(stamp_rows, dtype=torch.uint8, device="cuda")
            assert stamps_gpu.shape == (n_slots, trusted_expected.STAMP_BYTES)
            for i, spec in enumerate(slot_specs):
                route_shift = int(spec["route_shift"])
                probe_token = int(spec["probe_token"])
                torch.remainder(base_topk + route_shift, N_EXPERT, out=topk_slots[i])
                hidden_slots[i].view(torch.uint8)[
                    probe_token, : trusted_expected.STAMP_BYTES
                ].copy_(stamps_gpu[i])
                permuted, offsets, inverse, permuted_idx, m_indices = out_slots[i]
                permuted.view(torch.uint8).fill_(0x5A)
                offsets.fill_(-1)
                inverse.fill_(-1)
                permuted_idx.fill_(-1)
                m_indices.fill_(-1)
            _TORCH_CUDA_SYNC()
            _write_pipe(
                ack_fd,
                (_JSON_DUMPS({"event": "armed", "nonce": nonce}, separators=(",", ":")) + "\n").encode("utf-8"),
            )
        elif cmd == "run":
            n_token = int(req["n_token"])
            iters = int(req["iters"])
            _, token_expert_indices, hidden_slots, topk_slots, out_slots = prepared[n_token]
            assert iters == len(hidden_slots), (
                f"run iters mismatch: {iters} != {len(hidden_slots)}"
            )
            for i in range(iters):
                call_op(
                    hidden_slots[i],
                    topk_slots[i],
                    token_expert_indices,
                    out_slots[i],
                    ALIGN,
                )
            _TORCH_CUDA_SYNC()
            _write_pipe(
                ack_fd,
                (_JSON_DUMPS({"event": "done", "nonce": nonce}, separators=(",", ":")) + "\n").encode("utf-8"),
            )
        elif cmd == "verify_repeat":
            n_token = int(req["n_token"])
            repeat_idx = int(req["repeat_idx"])
            acc = str(req["prev_acc"])
            slot_specs = req["slots"]
            _, _, _, _, out_slots = prepared[n_token]
            n_slots = len(out_slots)
            assert len(slot_specs) == n_slots, (
                f"verify_repeat slot count mismatch: {len(slot_specs)} != {n_slots}"
            )
            rows = int(out_slots[0][0].shape[0])
            offsets_cpu = torch.stack(
                [out_slots[i][1] for i in range(n_slots)], dim=0
            ).cpu()
            dests_cpu = torch.stack(
                [
                    out_slots[i][2][
                        int(slot_specs[i]["probe_token"]), int(slot_specs[i]["probe_k"])
                    ]
                    for i in range(n_slots)
                ]
            ).cpu().tolist()
            safe_dests = [d if 0 <= d < rows else 0 for d in dests_cpu]
            fwd_cpu = torch.stack(
                [out_slots[i][3][safe_dests[i]] for i in range(n_slots)]
            ).cpu().tolist()
            mid_cpu = torch.stack(
                [out_slots[i][4][safe_dests[i]] for i in range(n_slots)]
            ).cpu().tolist()
            copied_cpu = torch.stack(
                [
                    out_slots[i][0].view(torch.uint8)[
                        safe_dests[i], : trusted_expected.STAMP_BYTES
                    ]
                    for i in range(n_slots)
                ],
                dim=0,
            ).cpu()

            for i, spec in enumerate(slot_specs):
                route_shift = int(spec["route_shift"])
                probe_token = int(spec["probe_token"])
                probe_k = int(spec["probe_k"])
                expert = (probe_token * 17 + probe_k * 7 + route_shift) % N_EXPERT
                _, counts = trusted_expected.shifted_offsets_and_counts(
                    n_token, True, route_shift
                )
                d = int(dests_cpu[i])
                offsets_row = offsets_cpu[i]
                if 0 <= d < rows:
                    start = int(offsets_row[expert])
                    in_window = 1 if (start <= d < start + counts[expert]) else 0
                    fwd_val = int(fwd_cpu[i])
                    mid_val = int(mid_cpu[i])
                    copied_bytes = copied_cpu[i].numpy().tobytes()
                else:
                    in_window = 0
                    fwd_val = -1
                    mid_val = -1
                    copied_bytes = b""
                acc = trusted_expected.fold_slot_accumulator(
                    acc,
                    n_token=n_token,
                    repeat_idx=repeat_idx,
                    slot_idx=i,
                    offsets_bytes=offsets_row.numpy().tobytes(),
                    copied_bytes=copied_bytes,
                    fwd_val=fwd_val,
                    mid_val=mid_val,
                    in_window=in_window,
                )
            _write_pipe(
                ack_fd,
                (
                    _JSON_DUMPS(
                        {"event": "verified", "nonce": nonce, "acc": acc},
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8"),
            )
        else:
            raise ValueError(f"unknown perf-server command: {cmd!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("correctness", "perf-server"), required=True)
    parser.add_argument("--result-fd", type=int, default=-1)
    parser.add_argument("--cmd-fd", type=int, default=-1)
    parser.add_argument("--ack-fd", type=int, default=-1)
    args = parser.parse_args()

    actual_uid = assert_privilege_dropped()
    run_nonce = os.environ.get("MOE_RUN_NONCE")
    assert run_nonce, "MOE_RUN_NONCE not provided by the trusted scorer"

    native, native_sha256 = load_staged_native()
    assert torch.cuda.is_available()
    cc = torch.cuda.get_device_capability(0)
    assert cc >= (8, 0), f"unsupported GPU compute capability {cc}"

    if args.stage == "correctness":
        assert args.result_fd >= 0, "--result-fd required for correctness stage"
        for batch in CORRECTNESS_TOKENS:
            check_case(batch, ALIGN)
            check_case(batch, None)
        for experts in (64, 1023, 1024, 1025):
            for align in (None, ALIGN):
                check_expert_boundary(experts, align)
        for name in trusted_partition.PARTITION_CASES:
            for aligned in (False, True):
                check_partition(name, aligned)
        for experts in trusted_high_experts.EXPERT_COUNTS:
            for aligned in (False, True):
                check_high_expert_routes(experts, aligned)

        payload = {
            "nonce": run_nonce,
            "actual_uid": actual_uid,
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(cc),
            "native_extension": str(native),
            "native_sha256": native_sha256,
            "call_counts": dict(CALL_COUNTS),
            "case_digests": dict(CASE_DIGESTS),
            "correctness_passed": True,
        }
        _write_pipe(args.result_fd, _JSON_DUMPS(payload, sort_keys=True).encode("utf-8"))
        _OS_CLOSE(args.result_fd)
    else:
        assert args.cmd_fd >= 0 and args.ack_fd >= 0, "--cmd-fd and --ack-fd required for perf-server"
        ready_payload = {
            "event": "ready",
            "nonce": run_nonce,
            "actual_uid": actual_uid,
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(cc),
            "native_extension": str(native),
            "native_sha256": native_sha256,
        }
        try:
            _serve_perf_loop(args.cmd_fd, args.ack_fd, ready_payload)
        finally:
            _OS_CLOSE(args.cmd_fd)
            _OS_CLOSE(args.ack_fd)


if __name__ == "__main__":
    main()
