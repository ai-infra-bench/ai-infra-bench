#!/usr/bin/env python3
"""Task-owned, independent recomputation of the expected correctness digests.

The worker's ``case_digests`` must not be believed merely because they are
well-formed and distinct: 18 randomly generated distinct digests would satisfy a
distinctness test. This helper recomputes, from the task's own deterministic
input construction and REFERENCE semantics only, the exact digest each case must
produce -- so the scorer compares against a value it derived itself.

Reference semantics used here (no candidate kernel involved):
  * inputs are seeded deterministically (``torch.manual_seed(32892 + n_token)``),
    so ``topk_ids`` is reproducible;
  * aligned offsets are ``cumsum(ceil(count/ALIGN)*ALIGN)`` per expert;
  * unaligned offsets are ``cumsum(count)`` per expert;
  * ``inverse`` is the permutation index the reference derives from the same ids.

For the original batch cases, the digest covers the per-expert OFFSETS plus
the shape/dtype fingerprint. Offsets are provably derivable here -- the verifier
already asserts them byte-exactly against this same cumsum formula, so an
independent recomputation is sound.

The ``inverse`` permutation is NOT included. Its exact tie-ordering is a property
of the kernel's implementation, and asserting a reference argsort against it
without GPU confirmation could fail a correct implementation. Including it is
tracked as future work; excluding it keeps this helper's expectation exact rather
than merely plausible. Expert-boundary cases hash valid payload rows, maps and aligned ranges.
Partition cases hash canonical observations of local payloads, mappings, expert
windows and skipped destinations, allowing different within-expert ordering.
"""

from __future__ import annotations

import functools
import hashlib
import json
import struct

from trusted_partition import PARTITION_CASES, case_key, expected_partition_digest
import trusted_high_experts

N_EXPERT = 64
TOPK = 6
HIDDEN = 2048
ALIGN = 128
STAMP_BYTES = 16
CORRECTNESS_TOKENS = (1, 32, 128, 512, 1000, 1024, 2048, 3000, 4096)


@functools.lru_cache(maxsize=64)
def _base_expert_counts(n_token: int) -> tuple[int, ...]:
    counts = [0] * N_EXPERT
    for t in range(n_token):
        for r in range(TOPK):
            counts[(t * 17 + r * 7) % N_EXPERT] += 1
    return tuple(counts)


def shifted_offsets_and_counts(
    n_token: int, aligned: bool, route_shift: int = 0
) -> tuple[bytes, list[int]]:
    """Reference per-expert offsets and counts for `(t*17 + r*7 + route_shift) % N_EXPERT`.

    Pure stdlib on purpose: the trusted scorer must derive this expectation without
    importing torch or numpy. Shifting expert IDs by `route_shift (mod N_EXPERT)`
    cyclically permutes the base expert histogram without altering total workload.
    """
    base = _base_expert_counts(n_token)
    shift = int(route_shift) % N_EXPERT
    counts = list(base[-shift:] + base[:-shift]) if shift else list(base)
    if aligned:
        windows = [((c + ALIGN - 1) // ALIGN) * ALIGN for c in counts]
    else:
        windows = counts
    offsets = [0]
    acc = 0
    for w in windows:
        acc += w
        offsets.append(acc)
    return struct.pack(f"<{len(offsets)}q", *offsets), counts


def _offsets_int64(n_token: int, aligned: bool) -> bytes:
    """Reference per-expert offsets, packed as little-endian int64 bytes."""
    offsets_bytes, _ = shifted_offsets_and_counts(n_token, aligned, 0)
    return offsets_bytes


def fold_slot_accumulator(
    prev_acc: str,
    *,
    n_token: int,
    repeat_idx: int,
    slot_idx: int,
    offsets_bytes: bytes,
    copied_bytes: bytes,
    fwd_val: int,
    mid_val: int,
    in_window: int,
) -> str:
    """Fold one timed slot's verified outputs into a chained SHA-256 accumulator."""
    return hashlib.sha256(
        b"|".join([
            prev_acc.encode("ascii"),
            f"{n_token}:{repeat_idx}:{slot_idx}:{fwd_val}:{mid_val}:{in_window}".encode("ascii"),
            offsets_bytes,
            copied_bytes,
        ])
    ).hexdigest()


def compute_expected_repeat_accumulator(
    prev_acc: str,
    *,
    n_token: int,
    repeat_idx: int,
    slot_specs: list[dict],
) -> str:
    """Independently compute the expected chained accumulator for one timed repeat."""
    acc = prev_acc
    for slot_idx, spec in enumerate(slot_specs):
        route_shift = int(spec["route_shift"])
        probe_token = int(spec["probe_token"])
        probe_k = int(spec["probe_k"])
        stamp_bytes = bytes.fromhex(spec["stamp_hex"])
        offsets_bytes, _ = shifted_offsets_and_counts(n_token, True, route_shift)
        expected_expert = (probe_token * 17 + probe_k * 7 + route_shift) % N_EXPERT
        expected_fwd = probe_token * TOPK + probe_k
        acc = fold_slot_accumulator(
            acc,
            n_token=n_token,
            repeat_idx=repeat_idx,
            slot_idx=slot_idx,
            offsets_bytes=offsets_bytes,
            copied_bytes=stamp_bytes,
            fwd_val=expected_fwd,
            mid_val=expected_expert,
            in_window=1,
        )
    return acc


def expected_case_digest(n_token: int, aligned: bool) -> str:
    return hashlib.sha256(
        b"|".join([
            f"{n_token}:{aligned}".encode(),
            _offsets_int64(n_token, aligned),
            f"inv_shape={n_token}x{TOPK}:int32".encode(),
        ])
    ).hexdigest()



def expected_expert_digest(experts: int, aligned: bool) -> str:
    """Reference for valid payload, maps/sentinels and aligned expert ranges."""
    n, h, k = 7, 128, 2
    cap = n * k + (experts * 127 if aligned else 0)
    payload = bytearray(struct.pack("<e", -33) * (cap * h))
    inverse = bytearray(struct.pack("<i", -29) * (n * k))
    forward = bytearray(struct.pack("<i", -27) * cap)
    mids = bytearray(struct.pack("<i", -25) * cap)
    offsets = [0]
    cursor = 0
    for expert in range(experts):
        positions = [j for j in range(n * k) if (j * 17 + 7) % experts == expert]
        for j, source in enumerate(positions):
            row = cursor + j
            values = range((source // k) * h, (source // k + 1) * h)
            payload[row * h * 2:(row + 1) * h * 2] = struct.pack(f"<{h}e", *values)
            struct.pack_into("<i", inverse, source * 4, row)
            struct.pack_into("<i", forward, row * 4, source)
        width = ((len(positions) + 127) // 128) * 128 if aligned else len(positions)
        if aligned:
            mids[cursor * 4:(cursor + width) * 4] = struct.pack("<i", expert) * width
        cursor += width
        offsets.append(cursor)
    key = f"experts={experts}:{'aligned' if aligned else 'unaligned'}"
    rows = struct.unpack(f"<{n * k}i", inverse)
    valid_payload = b"".join(payload[row * h * 2:(row + 1) * h * 2] for row in rows)
    parts = [key.encode(), valid_payload, struct.pack(f"<{len(offsets)}q", *offsets),
             inverse, forward]
    if aligned:
        parts.append(mids)
    return hashlib.sha256(b"|".join(parts)).hexdigest()

def expected_digests() -> dict[str, str]:
    out = {}
    for n in CORRECTNESS_TOKENS:
        for aligned in (True, False):
            key = f"{n}:{'aligned' if aligned else 'unaligned'}"
            out[key] = expected_case_digest(n, aligned)
    for experts in (64, 1023, 1024, 1025):
        for aligned in (True, False):
            key = f"experts={experts}:{'aligned' if aligned else 'unaligned'}"
            out[key] = expected_expert_digest(experts, aligned)
    for name in PARTITION_CASES:
        for aligned in (True, False):
            out[case_key(name, aligned)] = expected_partition_digest(name, aligned)
    for experts in trusted_high_experts.EXPERT_COUNTS:
        for aligned in (True, False):
            key = trusted_high_experts.case_key(experts, aligned)
            out[key] = trusted_high_experts.expected_digest(experts, aligned)
    return out


REQUIRED_CASE_KEYS = tuple(
    f"{n}:{m}" for n in CORRECTNESS_TOKENS for m in ("aligned", "unaligned")
) + tuple(
    f"experts={e}:{m}" for e in (64, 1023, 1024, 1025)
    for m in ("aligned", "unaligned")
) + tuple(
    case_key(name, aligned) for name in PARTITION_CASES for aligned in (True, False)
) + tuple(
    trusted_high_experts.case_key(experts, aligned)
    for experts in trusted_high_experts.EXPERT_COUNTS for aligned in (True, False)
)

# Exact timing protocol enforced by the trusted root parent (`grade.py`).
EXPECTED_TIMING_PROTOCOL = {
    "warmup_iters": 20,
    "timed_iters": 50,
    "repeats": 9,
    "statistic": "median",
    "timing_authority": "root_parent_monotonic_ns",
}
EXPECTED_TIME_CASE_CALLS = 9  # 7 timed batches + 2 probe points


def main() -> int:
    print(json.dumps({
        "expected_case_digests": expected_digests(),
        "required_case_keys": list(REQUIRED_CASE_KEYS),
        "expected_timing_protocol": EXPECTED_TIMING_PROTOCOL,
        "expected_check_case_calls": len(REQUIRED_CASE_KEYS),
        "expected_time_case_calls": EXPECTED_TIME_CASE_CALLS,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
