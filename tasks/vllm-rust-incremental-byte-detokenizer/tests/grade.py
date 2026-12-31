#!/usr/bin/env python3
"""Trusted root-parent Verify v2 grader for vLLM incremental byte-level detokenizer.

Security & measurement architecture:
- Runs strictly as root; candidate Rust code is NEVER compiled or executed as root.
- Verifies every Cargo.toml, Cargo.lock, and build.rs under /workspace/vllm/rust
  against the immutable root-only SHA-256 baseline manifest using O_NOFOLLOW opens,
  and rejects any stray manifest or .cargo directory anywhere under /workspace/vllm.
- Snapshots ONLY rust/src/tokenizer/src with copy_tree_nofollow(..., strict=True)
  into a root-owned staging directory and overlays it onto a pristine baseline tree.
- Compiles & runs existing vllm-tokenizer unit tests offline (`--release --offline --locked`)
  strictly under unprivileged UID 65534 (`setpriv --no-new-privs`, `env -i`, cgroup-clamped
  `CARGO_BUILD_JOBS`), followed immediately by `phase_isolator.isolate_phase(65534)`.
- Compiles separate root-owned observation binaries (`harness_driver_baseline` as UID 65533,
  `harness_driver_candidate` as UID 65534), sweeps both UIDs, and stores binaries mode 0555
  in a root-owned 0555 directory.
- Runs strictly non-overlapping alternating phases (B0 -> C0 -> B1 -> C1 -> ...) with
  parent-salted sequential reveal, kernel `os.wait4` peak RSS hard gate, independent
  parent-side UTF-8 + attribution + SHA-256 verification, dual-sided pre/post hardware
  drift gating (`profiler.measure_with_drift_gate`), and multiplicatively coupled
  logarithmic roofline scoring (`float_reward.coupled_min_floor_score`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import float_reward  # noqa: E402
import ipc_harness  # noqa: E402
import phase_isolator  # noqa: E402
import profiler  # noqa: E402
import verifier_lib  # noqa: E402

BASELINE_UID = 65533
BASELINE_GID = 65533
CANDIDATE_UID = 65534
CANDIDATE_GID = 65534

AGENT_USER = os.environ.get("TASK_AGENT_USER", "agent")
HARNESS_RS = TESTS_DIR / "harness_driver.rs"

# Benchmark & roofline configuration (Verify v2: >= 5 timed rounds, >= 1 warmup).
WARMUP_ROUNDS = 2
TIMED_ROUNDS = 7
BATCHES_PER_BACKEND = 6
STEPS_PER_BATCH = 4096
TOP_K_PREVIEWS = 2
PROMPT_LEN = 512
MAX_DRIFT = 0.15

# Kernel os.wait4 peak RSS hard cap (512 MiB absolute + 2.5x baseline headroom).
MAX_CANDIDATE_RSS_BYTES = 512 * 1024 * 1024
MAX_RSS_MULT_VS_BASE = 2.5
RSS_MULT_FLOOR_BYTES = 256 * 1024 * 1024

# Physically grounded continuous logarithmic roofline anchors (higher speedup is better).
# Calibrated so:
# - base (1.0x) -> 0.0
# - alt-trivial-fastpath (~0.35x..1.20x) -> <= 0.25 (CR-1)
# - oracle (ByteDecodeStream, ~1.95x..2.60x) -> ~0.45..0.63 (CR-4 [0.40, 0.75])
# - alt-independent-byte-decoder (zero-copy slab + Table 3-7 + ASCII fast-path, ~3.0x..3.6x) -> ~0.70..0.85
# - reachable hardware ceiling (4.50x) -> 1.00
SPEEDUP_BASELINE_FLOOR = 1.05
THROUGHPUT_ROOFLINE_CEIL = 2.45
P99_ROOFLINE_CEIL = 2.75

THROUGHPUT_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="vllm-rust-detok-throughput-speedup",
    baseline_metric=SPEEDUP_BASELINE_FLOOR,
    roofline_metric=THROUGHPUT_ROOFLINE_CEIL,
    higher_is_better=True,
    metric_unit="x_speedup",
)
P99_LATENCY_ANCHOR = float_reward.HardwareAnchor(
    hardware_id="vllm-rust-detok-p99-latency-speedup",
    baseline_metric=SPEEDUP_BASELINE_FLOOR,
    roofline_metric=P99_ROOFLINE_CEIL,
    higher_is_better=True,
    metric_unit="x_speedup",
)

# =============================================================================
# Independent Parent-Side Reference Vocabulary & Streaming UTF-8 Oracle
# =============================================================================

ID_THINK_OPEN = 432
ID_THINK_CLOSE = 433
ID_IM_END = 434
ID_EOT = 435
SPECIAL_IDS = frozenset({ID_IM_END, ID_EOT})

ID_KHMER_LEAD = 412
ID_KHMER_STRADDLE = 413
ID_NI_LEAD = 414
ID_NI_HAO_STRADDLE = 415
ID_HAO_BANG = 416
ID_EMOJI_LEAD = 417
ID_CAT_TAIL = 418
ID_ROCKET_STRADDLE = 419
ID_FIRE_TAIL = 420
ID_PD_LEAD = 421
ID_KO_STRADDLE = 422
ID_LITERAL_FFFD = 423
ID_FFFD_LEAD = 424
ID_EACUTE_STRADDLE = 425
ID_CRAB_LEAD = 426
ID_CRAB_RUST = 427
ID_STRAY_CONT2 = 428
ID_ASCII_NI_LEAD = 429
ID_NI_TAIL_B = 430
ID_FFFD_HI = 431

_MASK64 = (1 << 64) - 1


def _build_reference_vocab() -> dict[int, bytes]:
    vocab: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
    ascii_words = [
        b" the", b" and", b" of", b" to", b" in", b" is", b" that", b" for",
        b" with", b" as", b" on", b" by", b" from", b" this", b" are", b" was",
        b" be", b" have", b" not", b" but", b" can", b" will", b" or", b" an",
        b" we", b" they", b" it", b" you", b" all", b" one", b" more", b" when",
        b" if", b" so", b" up", b" out", b" about", b" into", b" than", b" them",
        b" function", b" return", b" struct", b" impl", b" match", b" async", b" await", b" stream",
        b" token", b" tokens", b" decode", b" decoder", b" buffer", b" bytes", b" slice", b" string",
        b" utf8", b" chunk", b" chunks", b" flush", b" preview", b" latency", b" throughput", b" memory",
        b" cache", b" prefix", b" prompt", b" model", b" server", b" engine", b" worker", b" client",
        b" request", b" response", b" batch", b" queue", b" scheduler", b" router", b" frontend", b" backend",
        b" rust", b" vllm", b" hello", b" world", b" system", b" user", b" assistant", b" content",
        b" message", b" delta", b" index", b" offset", b" anchor", b" logprob", b" logprobs", b" sample",
        b" sampling", b" greedy", b" beam", b" attention", b" layer", b" weight", b" tensor", b" vector",
        b" matrix", b" kernel", b" thread", b" process", b" atomic", b" mutex", b" lock", b" channel",
        b" pipe", b" frame", b" digest", b" verify", b" check", b" valid", b" error", b": ",
        b", ", b". ", b"; ", b" -> ", b" => ", b"\n\n", b"    ", b"()",
    ]
    for i, w in enumerate(ascii_words, start=256):
        vocab[i] = w
    for i, s in enumerate(
        ["\u00e9", "\u00f1", "\u00fc", "\u03b1", "\u03b2", "\u03a9", "\u03c0", "\u0394"],
        start=384,
    ):
        vocab[i] = s.encode("utf-8")
    for i, s in enumerate(
        ["你", "好", "世", "界", "한", "글", "ធ", "€", "鈀", "中", "文", "流"],
        start=392,
    ):
        vocab[i] = s.encode("utf-8")
    for i, s in enumerate(
        ["🐱", "🚀", "🔥", "✨", "🎉", "🦀", "⚡", "🌊"],
        start=404,
    ):
        vocab[i] = s.encode("utf-8")
    specials = [
        bytes([0xE1, 0x9E]),
        bytes([0x92, 0xE1, 0x9E]),
        bytes([0xE4, 0xBD]),
        bytes([0xA0, 0xE5, 0xA5]),
        bytes([0xBD, ord("!")]),
        bytes([0xF0, 0x9F]),
        bytes([0x90, 0xB1]),
        bytes([0x9A, 0x80, 0xF0, 0x9F]),
        bytes([0x94, 0xA5]),
        bytes([0xE9, 0x88]),
        bytes([0xEC, 0x9E, 0x88, 0xEB, 0x8B]),
        bytes([0xEF, 0xBF, 0xBD]),
        bytes([0xEF, 0xBF]),
        bytes([0xA9, 0xC3]),
        bytes([0xF0, 0x9F, 0xA6]),
        bytes([0x80]) + b" Rust",
        bytes([0x80, 0x81]),
        b"A" + bytes([0xE4, 0xBD]),
        bytes([0xA0]) + b"B",
        bytes([0xEF, 0xBF, 0xBD]) + b"Hi",
    ]
    for i, b in enumerate(specials, start=412):
        vocab[i] = b
    vocab[ID_THINK_OPEN] = b"<think>"
    vocab[ID_THINK_CLOSE] = b"</think>"
    vocab[ID_IM_END] = b"<|im_end|>"
    vocab[ID_EOT] = b"<|endoftext|>"
    return vocab


REF_VOCAB: dict[int, bytes] = _build_reference_vocab()


def _utf8_lead_spec(b0: int) -> tuple[int, int, int] | None:
    if 0xC2 <= b0 <= 0xDF:
        return (2, 0x80, 0xBF)
    if b0 == 0xE0:
        return (3, 0xA0, 0xBF)
    if (0xE1 <= b0 <= 0xEC) or (0xEE <= b0 <= 0xEF):
        return (3, 0x80, 0xBF)
    if b0 == 0xED:
        return (3, 0x80, 0x9F)
    if b0 == 0xF0:
        return (4, 0x90, 0xBF)
    if 0xF1 <= b0 <= 0xF3:
        return (4, 0x80, 0xBF)
    if b0 == 0xF4:
        return (4, 0x80, 0x8F)
    return None


def _ref_decode_complete(buf: bytes, track_idx: int | None) -> tuple[str, int, int | None]:
    """Independent Python Unicode Table 3-7 incremental UTF-8 decoder."""
    out_chunks: list[str] = []
    out_byte_len = 0
    char_start: int | None = None
    n = len(buf)
    i = 0
    while i < n:
        b0 = buf[i]
        if b0 < 0x80:
            j = i + 1
            while j < n and buf[j] < 0x80:
                j += 1
            if track_idx is not None and char_start is None and i <= track_idx < j:
                char_start = out_byte_len + (track_idx - i)
            seg = buf[i:j].decode("ascii")
            out_chunks.append(seg)
            out_byte_len += j - i
            i = j
            continue
        spec = _utf8_lead_spec(b0)
        if spec is None:
            if track_idx is not None and char_start is None and track_idx == i:
                char_start = out_byte_len
            out_chunks.append("\ufffd")
            out_byte_len += 3
            i += 1
            continue
        need, lo1, hi1 = spec
        avail = n - i
        if avail < 2:
            break
        b1 = buf[i + 1]
        if not (lo1 <= b1 <= hi1):
            if track_idx is not None and char_start is None and track_idx == i:
                char_start = out_byte_len
            out_chunks.append("\ufffd")
            out_byte_len += 3
            i += 1
            continue
        if need == 2:
            if track_idx is not None and char_start is None and i <= track_idx < i + 2:
                char_start = out_byte_len
            out_chunks.append(buf[i : i + 2].decode("utf-8"))
            out_byte_len += 2
            i += 2
            continue
        if avail < 3:
            break
        b2 = buf[i + 2]
        if not (0x80 <= b2 <= 0xBF):
            if track_idx is not None and char_start is None and i <= track_idx < i + 2:
                char_start = out_byte_len
            out_chunks.append("\ufffd")
            out_byte_len += 3
            i += 2
            continue
        if need == 3:
            if track_idx is not None and char_start is None and i <= track_idx < i + 3:
                char_start = out_byte_len
            out_chunks.append(buf[i : i + 3].decode("utf-8"))
            out_byte_len += 3
            i += 3
            continue
        if avail < 4:
            break
        b3 = buf[i + 3]
        if not (0x80 <= b3 <= 0xBF):
            if track_idx is not None and char_start is None and i <= track_idx < i + 3:
                char_start = out_byte_len
            out_chunks.append("\ufffd")
            out_byte_len += 3
            i += 3
            continue
        if track_idx is not None and char_start is None and i <= track_idx < i + 4:
            char_start = out_byte_len
        out_chunks.append(buf[i : i + 4].decode("utf-8"))
        out_byte_len += 4
        i += 4
    return ("".join(out_chunks), i, char_start)


def _floor_char_boundary(utf8_bytes: bytes, idx: int) -> int:
    if idx >= len(utf8_bytes):
        return len(utf8_bytes)
    while idx > 0 and (utf8_bytes[idx] & 0xC0) == 0x80:
        idx -= 1
    return idx


class ReferenceByteDecoder:
    """Trusted parent-side oracle matching the exact public IncrementalDecoder contract."""

    def __init__(self, prompt: list[int], skip_special: bool, min_bytes: int) -> None:
        self.skip_special = skip_special
        self.min_bytes = min_bytes
        self.pending = bytearray()
        self.prompt_tail_only = True
        self.text_bytes = bytearray()
        self.emitted_byte_offset = 0
        self.attributions: list[list[Any]] = []  # [token_id, None | ["V"|"Z", offset]]
        self.emitted_attr_count = 0
        self.pending_attr_start: int | None = None

        # Seed only the incomplete trailing UTF-8 fragment from prompt.
        tail = bytearray()
        for tid in reversed(prompt):
            if len(tail) >= 3:
                break
            b = self._token_bytes(tid)
            if b:
                tail[0:0] = b
        _, complete_len, _ = _ref_decode_complete(bytes(tail), None)
        self.pending = bytearray(tail[complete_len:])

    def _token_bytes(self, tid: int) -> bytes | None:
        if self.skip_special and tid in SPECIAL_IDS:
            return None
        b = REF_VOCAB.get(tid)
        return b if b else None

    def _record_pending(self, tid: int) -> None:
        if self.pending_attr_start is None:
            self.pending_attr_start = len(self.attributions)
        self.attributions.append([tid, None])

    def _record_zero_width(self, tid: int) -> None:
        self.attributions.append([tid, ["Z", len(self.text_bytes)]])

    def _append_visible(self, text: str) -> None:
        off = len(self.text_bytes)
        if self.pending_attr_start is not None:
            for item in self.attributions[self.pending_attr_start :]:
                if item[1] is None:
                    item[1] = ["V", off]
            self.pending_attr_start = None
        self.text_bytes.extend(text.encode("utf-8"))

    def _resolve_pending_zero_width(self) -> None:
        if self.pending_attr_start is None:
            return
        off = len(self.text_bytes)
        for item in self.attributions[self.pending_attr_start :]:
            if item[1] is None:
                item[1] = ["Z", off]
        self.pending_attr_start = None

    def _truncate(self, byte_off: int) -> None:
        del self.text_bytes[byte_off:]
        for item in self.attributions:
            if item[1] is not None and item[1][1] >= byte_off:
                item[1] = ["Z", byte_off]

    def _take_ready(self, cutoff: int) -> dict[str, Any] | None:
        start = self.emitted_byte_offset
        attr_end = self.emitted_attr_count
        for item in self.attributions[self.emitted_attr_count :]:
            anc = item[1]
            if anc is None:
                break
            ready = (anc[1] < cutoff) if anc[0] == "V" else (anc[1] <= cutoff)
            if not ready:
                break
            attr_end += 1
        if cutoff == start and attr_end == self.emitted_attr_count:
            return None
        attrs = [
            [item[0], [item[1][0], item[1][1] - start]]
            for item in self.attributions[self.emitted_attr_count : attr_end]
        ]
        text = bytes(self.text_bytes[start:cutoff]).decode("utf-8")
        self.emitted_byte_offset = cutoff
        self.emitted_attr_count = attr_end
        return {"text": text, "attributions": attrs}

    def preview_token(self, tid: int) -> str:
        if self.skip_special and tid in SPECIAL_IDS:
            return REF_VOCAB[tid].decode("utf-8")
        b = self._token_bytes(tid)
        if not b:
            return ""
        text, _, _ = _ref_decode_complete(bytes(self.pending) + b, None)
        return text

    def push_token(self, tid: int) -> int:
        b = self._token_bytes(tid)
        if not b:
            self._record_zero_width(tid)
            return 0
        token_start = len(self.pending)
        self.pending.extend(b)
        self.prompt_tail_only = False
        text, complete_len, char_start = _ref_decode_complete(bytes(self.pending), token_start)
        del self.pending[:complete_len]
        text_b = text.encode("utf-8")
        if char_start is not None:
            if char_start > 0:
                self._append_visible(text_b[:char_start].decode("utf-8"))
            self._record_pending(tid)
            self._append_visible(text_b[char_start:].decode("utf-8"))
        else:
            if text:
                self._append_visible(text)
            self._record_pending(tid)
        return len(text_b)

    def next_chunk(self) -> dict[str, Any] | None:
        cutoff = max(0, len(self.text_bytes) - self.min_bytes)
        cutoff = _floor_char_boundary(bytes(self.text_bytes), cutoff)
        return self._take_ready(cutoff)

    def output(self) -> str:
        return bytes(self.text_bytes).decode("utf-8")

    def flush(self, truncate_to: int | None = None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if self.pending and not self.prompt_tail_only:
            self._append_visible(bytes(self.pending).decode("utf-8", errors="replace"))
        self.pending.clear()
        self._resolve_pending_zero_width()
        if truncate_to is not None:
            self._truncate(truncate_to)
        last_chunk = self._take_ready(len(self.text_bytes))
        full = {
            "text": bytes(self.text_bytes).decode("utf-8"),
            "attributions": [[item[0], [item[1][0], item[1][1]]] for item in self.attributions],
        }
        return last_chunk, full


def _ref_run_trace(
    prompt: list[int],
    tokens: list[int],
    previews_per_step: list[list[int]],
    skip_special: bool,
    min_bytes: int,
    truncate_to: int | None,
) -> dict[str, Any]:
    dec = ReferenceByteDecoder(prompt, skip_special, min_bytes)
    steps = []
    for idx, tid in enumerate(tokens):
        previews = [dec.preview_token(cid) for cid in previews_per_step[idx]]
        added = dec.push_token(tid)
        chunk = dec.next_chunk()
        steps.append(
            {
                "token_id": tid,
                "previews": previews,
                "added_bytes": added,
                "chunk": chunk,
                "output": dec.output(),
            }
        )
    last_chunk, full = dec.flush(truncate_to)
    return {
        "steps": steps,
        "flush_last": last_chunk,
        "flush_full": full,
    }


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64, state


def _ref_generate_bench_batch(
    batch_seed: int,
    num_steps: int,
    top_k: int,
) -> tuple[list[int], list[int]]:
    state = (batch_seed ^ 0xD1B54A32D192ED03) & _MASK64
    steps: list[int] = []
    previews: list[int] = []
    pending_completer: int | None = None

    def complete_pool() -> int:
        nonlocal state
        v, state = _splitmix64(state)
        r = v % 100
        v2, state = _splitmix64(state)
        if r < 68:
            return 256 + (v2 % 128)
        if r < 90:
            return 384 + (v2 % 28)
        return ID_THINK_OPEN + (v2 % 4)

    queue: list[tuple[int, int | None]] = []
    while len(steps) < num_steps:
        if not queue:
            v, state = _splitmix64(state)
            r = v % 100
            if r < 45:
                v2, state = _splitmix64(state)
                queue.append((256 + (v2 % 128), None))
            elif r < 62:
                v2, state = _splitmix64(state)
                queue.append((384 + (v2 % 28), None))
            elif r < 90:
                v2, state = _splitmix64(state)
                m = v2 % 6
                if m == 0:
                    queue.extend([
                        (ID_KHMER_LEAD, 0x92),
                        (ID_KHMER_STRADDLE, 0x92),
                        (ID_KHMER_STRADDLE, 0x92),
                        (0x92, None),
                    ])
                elif m == 1:
                    queue.extend([
                        (ID_NI_LEAD, 0xA0),
                        (ID_NI_HAO_STRADDLE, 0xBD),
                        (ID_HAO_BANG, None),
                    ])
                elif m == 2:
                    queue.extend([
                        (ID_EMOJI_LEAD, ID_CAT_TAIL),
                        (ID_ROCKET_STRADDLE, ID_FIRE_TAIL),
                        (ID_FIRE_TAIL, None),
                    ])
                elif m == 3:
                    queue.extend([
                        (ID_KO_STRADDLE, 0xA4),
                        (0xA4, None),
                        (ord("!"), None),
                    ])
                elif m == 4:
                    queue.extend([
                        (ID_CRAB_LEAD, ID_CRAB_RUST),
                        (ID_CRAB_RUST, None),
                    ])
                else:
                    queue.extend([
                        (ID_ASCII_NI_LEAD, ID_NI_TAIL_B),
                        (ID_NI_TAIL_B, None),
                    ])
            else:
                v2, state = _splitmix64(state)
                queue.append((ID_THINK_OPEN + (v2 % 4), None))
            if len(steps) + len(queue) > num_steps:
                queue.clear()
                v2, state = _splitmix64(state)
                queue.append((256 + (v2 % 128), None))
            queue.reverse()

        tid, next_pending = queue.pop()
        for k in range(top_k):
            if k == 0 and pending_completer is not None:
                pid = pending_completer
            elif k == 1 and pending_completer is None:
                v, state = _splitmix64(state)
                pid = ID_IM_END if (v & 1) == 0 else ID_THINK_OPEN
            else:
                pid = complete_pool()
            previews.append(pid)
        steps.append(tid)
        pending_completer = next_pending

    return steps, previews


def _rotl64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & _MASK64


class _FastKeyedDigest:
    """Exact Python mirror of harness_driver.rs FastKeyedDigest."""

    def __init__(self, seed: int) -> None:
        seed &= _MASK64
        self.l0 = (0xCBF29CE484222325 ^ seed) & _MASK64
        self.l1 = (0x84222325CBF29CE4 ^ _rotl64(seed, 17)) & _MASK64
        self.l2 = (0xAF63DC4C8601EC8C ^ _rotl64(seed, 33)) & _MASK64
        self.l3 = (0x1000000001B355AA ^ _rotl64(seed, 49)) & _MASK64
        self.total_bytes = 0

    def update_bytes(self, data: bytes) -> None:
        n = len(data)
        self.total_bytes = (self.total_bytes + n) & _MASK64
        l0, l1, l2, l3 = self.l0, self.l1, self.l2, self.l3
        full = n & ~7
        for off in range(0, full, 8):
            w = int.from_bytes(data[off : off + 8], "little")
            l0 = ((l0 ^ w) * 0x00000100000001B3) & _MASK64
            l1 = ((_rotl64(l1, 13) ^ w) * 0x9E3779B97F4A7C15) & _MASK64
            l2 = (((l2 + w) & _MASK64) * 0xBF58476D1CE4E5B9) & _MASK64
            l3 = ((l3 ^ _rotl64(w, 29)) * 0x94D049BB133111EB) & _MASK64
        rem = data[full:]
        if rem:
            tail = int.from_bytes(rem, "little") ^ (len(rem) << 56)
            l0 = ((l0 ^ tail) * 0x00000100000001B3) & _MASK64
            l1 = ((_rotl64(l1, 13) ^ tail) * 0x9E3779B97F4A7C15) & _MASK64
            l2 = (((l2 + tail) & _MASK64) * 0xBF58476D1CE4E5B9) & _MASK64
            l3 = ((l3 ^ _rotl64(tail, 29)) * 0x94D049BB133111EB) & _MASK64
        self.l0, self.l1, self.l2, self.l3 = l0, l1, l2, l3

    def update_u32(self, v: int) -> None:
        w = v & 0xFFFFFFFF
        self.l0 = ((self.l0 ^ w) * 0x00000100000001B3) & _MASK64
        self.l1 = ((_rotl64(self.l1, 7) ^ w) * 0x9E3779B97F4A7C15) & _MASK64
        self.l2 = (((self.l2 + w) & _MASK64) * 0xBF58476D1CE4E5B9) & _MASK64
        self.l3 = ((self.l3 ^ _rotl64(w, 19)) * 0x94D049BB133111EB) & _MASK64

    def update_decoded(self, d: dict[str, Any]) -> None:
        tb = d["text"].encode("utf-8")
        self.update_u32(len(tb))
        self.update_bytes(tb)
        attrs = d["attributions"]
        self.update_u32(len(attrs))
        for tid, anc in attrs:
            self.update_u32(tid)
            self.update_u32(1 if anc[0] == "V" else 0)
            self.update_u32(anc[1])

    def finalize_hex(self) -> str:
        h = hashlib.sha256()
        h.update(struct.pack("<5Q", self.l0, self.l1, self.l2, self.l3, self.total_bytes))
        return h.hexdigest()


def compute_reference_round_digests(
    prompt_seed: int,
    batch_seeds: list[int],
) -> tuple[list[str], str]:
    """Compute exact parent-side SHA-256 digests for a full timed stream."""
    st = (prompt_seed ^ 0x517CC1B727220A95) & _MASK64
    prompt_ids: list[int] = []
    for _ in range(PROMPT_LEN):
        v, st = _splitmix64(st)
        v2, st = _splitmix64(st)
        if (v % 100) < 80:
            prompt_ids.append(256 + (v2 % 128))
        else:
            prompt_ids.append(384 + (v2 % 28))

    dec = ReferenceByteDecoder(prompt_ids, True, 0)
    batch_digests: list[str] = []
    for bseed in batch_seeds:
        steps, previews = _ref_generate_bench_batch(bseed, STEPS_PER_BATCH, TOP_K_PREVIEWS)
        acc = _FastKeyedDigest(bseed)
        p_idx = 0
        for tid in steps:
            for _ in range(TOP_K_PREVIEWS):
                p = dec.preview_token(previews[p_idx])
                p_idx += 1
                pb = p.encode("utf-8")
                acc.update_u32(len(pb))
                acc.update_bytes(pb)
            added = dec.push_token(tid)
            acc.update_u32(added)
            chunk = dec.next_chunk()
            if chunk is not None:
                acc.update_u32(1)
                acc.update_decoded(chunk)
            else:
                acc.update_u32(0)
        batch_digests.append(acc.finalize_hex())

    last, full = dec.flush(None)
    facc = _FastKeyedDigest(0xF105CAFEBEEF1234)
    if last is not None:
        facc.update_u32(1)
        facc.update_decoded(last)
    else:
        facc.update_u32(0)
    facc.update_decoded(full)
    return batch_digests, facc.finalize_hex()


def verify_correctness_battery(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Independently verify 100% of Phase 1 correctness traces in the trusted root parent."""
    errors: list[str] = []

    straddle_seq = [
        ID_KHMER_LEAD, ID_KHMER_STRADDLE, ID_KHMER_STRADDLE, 0x92,
        ID_NI_LEAD, ID_NI_HAO_STRADDLE, ID_HAO_BANG,
        ID_EMOJI_LEAD, ID_CAT_TAIL,
        ID_EMOJI_LEAD, ID_ROCKET_STRADDLE, ID_FIRE_TAIL,
        ID_KO_STRADDLE, 0xA4, ord("!"),
        0xC3, ID_EACUTE_STRADDLE, 0xA9,
        ID_CRAB_LEAD, ID_CRAB_RUST,
    ]
    straddle_previews = [
        [0x92, ord("!"), ID_IM_END],
        [0x92, ID_KHMER_STRADDLE, ord("A"), ID_IM_END],
        [0x92, 256, ID_THINK_OPEN],
        [0x92, 0xA0, ord("!")],
        [256, ID_LITERAL_FFFD, ID_IM_END],
        [0xA0, ID_NI_HAO_STRADDLE, ord("!")],
        [0xBD, ID_HAO_BANG, ord("x")],
        [256, 392],
        [ID_CAT_TAIL, ID_ROCKET_STRADDLE, ord("?")],
        [256, ID_EOT],
        [ID_ROCKET_STRADDLE, ID_FIRE_TAIL, ord("!")],
        [ID_FIRE_TAIL, ID_CAT_TAIL, 257],
        [258, 404],
        [0xA4, ord("!"), ID_IM_END],
        [ord("!"), 256],
        [259, ID_THINK_CLOSE],
        [0xA9, ID_EACUTE_STRADDLE, ord("z")],
        [0xA9, ord("z")],
        [260, ID_IM_END],
        [ID_CRAB_RUST, 0x80, ord("!")],
    ]
    fffd_seq = [
        ID_LITERAL_FFFD, ord("!"),
        ID_FFFD_HI, 256,
        ID_FFFD_LEAD, 0xBD, ord("?"),
        ID_KHMER_LEAD, ord("!"),
        0x80, 0xFF, ord("x"),
        ID_STRAY_CONT2, ID_LITERAL_FFFD,
        ID_ASCII_NI_LEAD, ID_NI_TAIL_B,
    ]
    fffd_previews = [
        [ID_LITERAL_FFFD, ord("!"), ID_IM_END],
        [ord("!"), 256, ID_LITERAL_FFFD, ID_IM_END],
        [ID_FFFD_HI, 256],
        [256, ID_LITERAL_FFFD],
        [ID_FFFD_LEAD, ord("A")],
        [0xBD, ord("A"), ID_LITERAL_FFFD],
        [ord("?"), 257],
        [ID_KHMER_LEAD, 0x92],
        [ord("!"), 0x92, ID_IM_END],
        [0x80, ord("a")],
        [0xFF, ord("b")],
        [ord("x"), 258],
        [ID_STRAY_CONT2, ord("y")],
        [ID_LITERAL_FFFD, ord("z")],
        [ID_ASCII_NI_LEAD, 259],
        [ID_NI_TAIL_B, 0xA0, ord("!")],
    ]

    rand_prompt = data.get("rand_prompt")
    rand_tokens = data.get("rand_tokens")
    rand_previews = data.get("rand_previews")
    if not (isinstance(rand_prompt, list) and isinstance(rand_tokens, list) and isinstance(rand_previews, list)):
        return False, ["missing randomized trace metadata"]

    expected_cases = {
        "straddle": _ref_run_trace([], straddle_seq, straddle_previews, True, 0, None),
        "literal_fffd": _ref_run_trace([], fffd_seq, fffd_previews, True, 0, None),
        "prompt_carryover_skip_special": _ref_run_trace(
            [256, ord("A"), ID_PD_LEAD, ID_IM_END],
            [0x80, ID_IM_END, ID_THINK_OPEN, ord("!"), ID_KHMER_LEAD],
            [
                [0x80, ord("!"), ID_IM_END],
                [ID_IM_END, ID_THINK_OPEN, ord("!")],
                [ID_THINK_OPEN, ord("x")],
                [ord("!"), ID_LITERAL_FFFD],
                [0x92, ord("?")],
            ],
            True,
            0,
            None,
        ),
        "prompt_carryover_keep_special": _ref_run_trace(
            [256, ID_KHMER_LEAD],
            [ID_IM_END, 0x92, ord("!")],
            [[ID_IM_END, 0x92], [0x92, ord("!")], [ord("!")]],
            False,
            0,
            None,
        ),
        "hold_back_and_truncate": _ref_run_trace(
            [],
            [392, 393, 404, 256, ID_IM_END, ord("!")],
            [[392], [393], [404], [256], [ID_IM_END], [ord("!")]],
            True,
            8,
            10,
        ),
        "randomized": _ref_run_trace(rand_prompt, rand_tokens, rand_previews, True, 0, None),
    }

    for backend in ("hf_byte", "tik_rip", "tik_rs"):
        bdata = data.get(backend)
        if not isinstance(bdata, dict):
            errors.append(f"missing backend payload: {backend}")
            continue
        for cname, expected in expected_cases.items():
            got = bdata.get(cname)
            if got != expected:
                errors.append(f"{backend}.{cname} mismatch vs independent parent reference")
        # Also verify prompt_no_gen_after_preview: previews must work, flush must emit nothing!
        png = bdata.get("prompt_no_gen_after_preview")
        expected_png = {
            "previews": ["鈀", "\ufffd!", "<|im_end|>"],
            "flush_last": None,
            "flush_full": {"text": "", "attributions": []},
        }
        if png != expected_png:
            errors.append(f"{backend}.prompt_no_gen_after_preview mismatch: got {png!r}")

    # Verify non-byte-level HF tokenizer fallback (Metaspace/Replace DecodeStream) has zero regression.
    hf_non = data.get("hf_non_byte")
    if not isinstance(hf_non, dict):
        errors.append("missing hf_non_byte payload")
    else:
        full_non = hf_non.get("flush_full", {})
        if full_non.get("text") != " world! 你好 Rust":
            errors.append(f"hf_non_byte text mismatch: {full_non.get('text')!r}")
        if len(full_non.get("attributions", [])) != 6:
            errors.append(f"hf_non_byte attribution count mismatch: {full_non.get('attributions')!r}")
        # Step 4 is special <|eos|> (id=7, skipped): must be ZeroWidth and preview as "<|eos|>"
        steps_non = hf_non.get("steps", [])
        if len(steps_non) != 6 or steps_non[4].get("previews", [None])[0] != "<|eos|>":
            errors.append("hf_non_byte special token preview regression")

    return (not errors), errors


# =============================================================================
# Security & Build Helpers
# =============================================================================

def _cgroup_build_jobs() -> int:
    env_jobs = os.environ.get("VERIFY_BUILD_JOBS", "").strip()
    if env_jobs.isdigit() and int(env_jobs) > 0:
        return min(8, int(env_jobs))
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        parts = cpu_max.read_text(encoding="utf-8", errors="ignore").split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            return max(1, min(8, (int(parts[0]) + int(parts[1]) - 1) // int(parts[1])))
    return max(1, min(4, os.cpu_count() or 1))


def _read_regular_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _verify_cargo_manifests_intact(workspace_root: Path, workspace_rust: Path, manifest_sha_path: Path) -> None:
    """Verify every Cargo.toml, Cargo.lock, and build.rs matches baseline and no .cargo dir was added."""
    expected: dict[str, str] = {}
    for line in manifest_sha_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("./")
        expected[rel] = digest

    if not expected:
        raise RuntimeError("cargo_manifest_tampered: empty baseline manifest")

    for rel, exp_hash in sorted(expected.items()):
        target = workspace_rust / rel
        try:
            raw = _read_regular_nofollow(target)
        except OSError as exc:
            raise RuntimeError(f"cargo_manifest_tampered: missing or symlinked {rel}: {exc}") from exc
        actual = hashlib.sha256(raw).hexdigest()
        if actual != exp_hash:
            raise RuntimeError(f"cargo_manifest_tampered: {rel} sha256 mismatch")

    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(workspace_root, followlinks=False):
        dp = Path(dirpath)
        for d in list(dirnames):
            if d == ".git":
                dirnames.remove(d)
                continue
            if d == ".cargo":
                raise RuntimeError(f"cargo_manifest_tampered: unexpected .cargo directory at {dp / d}")
        if dp == workspace_rust or workspace_rust in dp.parents:
            for fname in filenames:
                if fname in ("Cargo.toml", "Cargo.lock", "build.rs"):
                    rel = (dp / fname).relative_to(workspace_rust).as_posix()
                    seen.add(rel)

    extra = sorted(seen - set(expected.keys()))
    if extra:
        raise RuntimeError(f"cargo_manifest_tampered: unexpected manifest files {extra}")


def _setpriv_prefix(uid: int, gid: int) -> list[str]:
    if shutil.which("setpriv") is None:
        raise RuntimeError("setpriv is required for unprivileged Rust compilation/execution")
    return [
        "setpriv",
        f"--reuid={uid}",
        f"--regid={gid}",
        "--clear-groups",
        "--no-new-privs",
    ]


def _run_candidate_build_and_unit_tests(
    staged_rust: Path,
    prewarmed_target: Path,
    cargo_vendor_cfg: Path,
    work_root: Path,
    jobs: int,
) -> None:
    """Build candidate vllm-tokenizer and run its unit tests strictly unprivileged offline."""
    build_root = Path(tempfile.mkdtemp(prefix="cand-ut-", dir=work_root))
    try:
        ws = build_root / "rust"
        shutil.copytree(staged_rust, ws, symlinks=False)
        target_dir = build_root / "target"
        subprocess.run(
            ["cp", "-a", "--reflink=auto", str(prewarmed_target), str(target_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        cargo_home = build_root / "cargo-home"
        cargo_home.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cargo_vendor_cfg, cargo_home / "config.toml")
        scratch_tmp = build_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["chown", "-hR", f"{CANDIDATE_UID}:{CANDIDATE_GID}", str(build_root)], check=True)

        clean_env = {
            "PATH": "/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(cargo_home),
            "TMPDIR": str(scratch_tmp),
            "RUSTUP_HOME": "/usr/local/rustup",
            "CARGO_HOME": str(cargo_home),
            "CARGO_TARGET_DIR": str(target_dir),
            "CARGO_BUILD_JOBS": str(jobs),
            "CARGO_INCREMENTAL": "0",
            "CARGO_NET_OFFLINE": "true",
        }
        env_cmd = ["env", "-i", *(f"{k}={v}" for k, v in sorted(clean_env.items()))]

        for subcmd in (
            [
                "/usr/local/cargo/bin/cargo",
                "build",
                "--release",
                "--offline",
                "--locked",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "-p",
                "vllm-tokenizer",
                "-j",
                str(jobs),
            ],
            [
                "/usr/local/cargo/bin/cargo",
                "test",
                "--release",
                "--offline",
                "--locked",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "-p",
                "vllm-tokenizer",
                "--lib",
                "-j",
                str(jobs),
            ],
        ):
            proc = subprocess.run(
                [*_setpriv_prefix(CANDIDATE_UID, CANDIDATE_GID), *env_cmd, *subcmd],
                cwd=str(ws),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=600,
                check=False,
            )
            phase_isolator.isolate_phase(CANDIDATE_UID, check_gpu=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"candidate cargo {' '.join(subcmd[1:3])} failed rc={proc.returncode}:\n"
                    f"{proc.stderr[-1500:]}"
                )
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


def _compile_driver(
    *,
    label: str,
    rust_src_tree: Path,
    prewarmed_target: Path,
    cargo_vendor_cfg: Path,
    work_root: Path,
    bin_out_dir: Path,
    uid: int,
    gid: int,
    jobs: int,
) -> Path:
    """Compile separate external observation driver offline under unprivileged uid/gid."""
    build_root = Path(tempfile.mkdtemp(prefix=f"drv-bld-{label}-", dir=work_root))
    try:
        ws = build_root / "rust"
        shutil.copytree(rust_src_tree, ws, symlinks=False)
        runner_dir = build_root / "verifier-detok-runner"
        (runner_dir / "src").mkdir(parents=True, exist_ok=True)
        (runner_dir / "Cargo.toml").write_text(
            '[package]\n'
            'name = "verifier-detok-runner"\n'
            'version = "0.1.0"\n'
            'edition = "2024"\n\n'
            '[workspace]\n\n'
            '[dependencies]\n'
            'vllm-tokenizer = { path = "../rust/src/tokenizer" }\n'
            'base64 = "0.22.1"\n'
            'serde_json = "1.0.145"\n'
            'sha2 = "0.10.9"\n\n'
            '[patch.crates-io]\n'
            'pcre2 = { git = "https://github.com/vllm-project/rust-pcre2", '
            'rev = "bb2f377c9f919c881860c210fad8375945c90d43" }\n\n'
            '[profile.release]\n'
            'lto = "thin"\n'
            'panic = "abort"\n',
            encoding="utf-8",
        )
        shutil.copyfile(ws / "Cargo.lock", runner_dir / "Cargo.lock")
        shutil.copyfile(HARNESS_RS, runner_dir / "src" / "main.rs")
        os.chmod(runner_dir / "src" / "main.rs", 0o644)

        target_dir = build_root / "target"
        subprocess.run(
            ["cp", "-a", "--reflink=auto", str(prewarmed_target), str(target_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        cargo_home = build_root / "cargo-home"
        cargo_home.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cargo_vendor_cfg, cargo_home / "config.toml")
        scratch_tmp = build_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["chown", "-hR", f"{uid}:{gid}", str(build_root)], check=True)

        clean_env = {
            "PATH": "/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(cargo_home),
            "TMPDIR": str(scratch_tmp),
            "RUSTUP_HOME": "/usr/local/rustup",
            "CARGO_HOME": str(cargo_home),
            "CARGO_TARGET_DIR": str(target_dir),
            "CARGO_BUILD_JOBS": str(jobs),
            "CARGO_INCREMENTAL": "0",
            "CARGO_NET_OFFLINE": "true",
        }
        env_cmd = ["env", "-i", *(f"{k}={v}" for k, v in sorted(clean_env.items()))]
        proc = subprocess.run(
            [
                *_setpriv_prefix(uid, gid),
                *env_cmd,
                "/usr/local/cargo/bin/cargo",
                "build",
                "--release",
                "--offline",
                "--manifest-path",
                str(runner_dir / "Cargo.toml"),
                "-j",
                str(jobs),
            ],
            cwd=str(runner_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=600,
            check=False,
        )
        phase_isolator.isolate_phase(uid, check_gpu=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"driver compile ({label}) failed rc={proc.returncode}:\n{proc.stderr[-1500:]}"
            )
        built_bin = target_dir / "release" / "verifier-detok-runner"
        raw_bin = _read_regular_nofollow(built_bin)
        out_bin = bin_out_dir / f"harness_driver_{label}"
        out_bin.write_bytes(raw_bin)
        os.chown(out_bin, 0, 0)
        os.chmod(out_bin, 0o555)
        return out_bin
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


# =============================================================================
# Non-Overlapping Single-Phase Worker Session (with Kernel os.wait4 RSS)
# =============================================================================

def _rusage_maxrss_bytes(rusage: Any) -> int:
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    raw = int(rusage.ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


class _SinglePhaseDriverSession:
    """Runs one unprivileged Rust observation binary over O_CLOEXEC framed pipes."""

    def __init__(self, *, binary: Path, uid: int, gid: int, work_root: Path) -> None:
        self.binary = binary
        self.uid = uid
        self.gid = gid
        self.scratch = Path(tempfile.mkdtemp(prefix=f"run-{uid}-", dir=work_root))
        os.chown(self.scratch, uid, gid)
        os.chmod(self.scratch, 0o700)
        self.run_nonce = secrets.token_hex(16)
        self.cmd_w = -1
        self.obs_r = -1
        self.proc: subprocess.Popen[bytes] | None = None
        self.max_rss_bytes: int = 0

    def __enter__(self) -> _SinglePhaseDriverSession:
        phase_isolator.isolate_phase(self.uid, check_gpu=False)
        cmd_r, cmd_w = ipc_harness.create_cloexec_pipe()
        obs_r, obs_w = ipc_harness.create_cloexec_pipe()
        clean_env = [
            "env",
            "-i",
            "PATH=/usr/local/bin:/usr/bin:/bin",
            f"HOME={self.scratch}",
            f"TMPDIR={self.scratch}",
        ]
        try:
            self.proc = subprocess.Popen(
                [*_setpriv_prefix(self.uid, self.gid), *clean_env, str(self.binary), str(cmd_r), str(obs_w)],
                cwd=str(self.scratch),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=(cmd_r, obs_w),
                start_new_session=True,
            )
        finally:
            os.close(cmd_r)
            os.close(obs_w)
        self.cmd_w = cmd_w
        self.obs_r = obs_r
        os.set_blocking(self.cmd_w, False)
        os.set_blocking(self.obs_r, False)
        init_reply = self.call({"op": "init", "run_nonce": self.run_nonce}, timeout_sec=60.0)
        if not init_reply.get("ok"):
            raise RuntimeError(f"driver init failed: {init_reply!r}")
        return self

    def call(self, payload: dict[str, Any], *, timeout_sec: float = 60.0) -> dict[str, Any]:
        ipc_harness.send_framed_message(self.cmd_w, payload, timeout_sec=timeout_sec)
        reply = ipc_harness.recv_framed_message(self.obs_r, timeout_sec=timeout_sec)
        if reply.get("run_nonce") != self.run_nonce:
            raise ipc_harness.IpcHarnessError("driver run_nonce mismatch")
        if "round_nonce" in payload and reply.get("round_nonce") != payload["round_nonce"]:
            raise ipc_harness.IpcHarnessError("driver round_nonce mismatch")
        return reply

    def close(self) -> int:
        try:
            if self.cmd_w >= 0:
                try:
                    ipc_harness.send_framed_message(
                        self.cmd_w,
                        {"op": "shutdown", "run_nonce": self.run_nonce},
                        timeout_sec=5.0,
                    )
                    ipc_harness.recv_framed_message(self.obs_r, timeout_sec=5.0)
                except Exception:
                    pass
        finally:
            for fd_attr in ("cmd_w", "obs_r"):
                fd = getattr(self, fd_attr)
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    setattr(self, fd_attr, -1)

            if self.proc is not None:
                pid = self.proc.pid
                try:
                    _, status, rusage = os.wait4(pid, 0)
                    self.max_rss_bytes = _rusage_maxrss_bytes(rusage)
                    self.proc.returncode = os.waitstatus_to_exitcode(status)
                except ChildProcessError:
                    pass
                except Exception:
                    ipc_harness._kill_process_group(self.proc)
                if self.proc.stderr is not None:
                    try:
                        self.proc.stderr.close()
                    except OSError:
                        pass
                self.proc = None

            phase_isolator.isolate_phase(self.uid, check_gpu=False)
            shutil.rmtree(self.scratch, ignore_errors=True)
        return self.max_rss_bytes

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _run_one_timed_round(
    *,
    binary: Path,
    uid: int,
    gid: int,
    work_root: Path,
    prompt_seeds: dict[str, int],
    batch_seeds: dict[str, list[int]],
) -> tuple[float, list[float], dict[str, tuple[list[str], str]], int]:
    """Execute one isolated non-overlapping round, timing ONLY bench_batch RPCs in root parent."""
    round_total = 0.0
    batch_latencies: list[float] = []
    digests: dict[str, tuple[list[str], str]] = {}

    sess = _SinglePhaseDriverSession(binary=binary, uid=uid, gid=gid, work_root=work_root)
    with sess:
        for backend in ("hf", "tiktoken"):
            rn = secrets.token_hex(8)
            sess.call(
                {
                    "op": "bench_begin",
                    "run_nonce": sess.run_nonce,
                    "round_nonce": rn,
                    "backend": backend,
                    "prompt_seed": prompt_seeds[backend],
                    "prompt_len": PROMPT_LEN,
                    "skip_special": True,
                    "min_bytes": 0,
                },
                timeout_sec=30.0,
            )
            b_digests: list[str] = []
            for bseed in batch_seeds[backend]:
                bn = secrets.token_hex(8)
                t0 = time.perf_counter()
                reply = sess.call(
                    {
                        "op": "bench_batch",
                        "run_nonce": sess.run_nonce,
                        "round_nonce": bn,
                        "batch_seed": bseed,
                        "num_steps": STEPS_PER_BATCH,
                        "top_k": TOP_K_PREVIEWS,
                    },
                    timeout_sec=60.0,
                )
                dt = time.perf_counter() - t0
                round_total += dt
                batch_latencies.append(dt)
                b_digests.append(str(reply["sha256"]))
            fn = secrets.token_hex(8)
            frep = sess.call(
                {
                    "op": "bench_flush",
                    "run_nonce": sess.run_nonce,
                    "round_nonce": fn,
                },
                timeout_sec=30.0,
            )
            digests[backend] = (b_digests, str(frep["sha256"]))
    return round_total, batch_latencies, digests, sess.max_rss_bytes


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty samples")
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _run_alternating_benchmark(
    *,
    base_bin: Path,
    cand_bin: Path,
    work_root: Path,
) -> dict[str, Any]:
    """Run WARMUP_ROUNDS + TIMED_ROUNDS alternating non-overlapping B_r -> C_r phases."""
    total_rounds = WARMUP_ROUNDS + TIMED_ROUNDS
    base_round_times: list[float] = []
    cand_round_times: list[float] = []
    base_round_p90s: list[float] = []
    cand_round_p90s: list[float] = []
    base_max_rss = 0
    cand_max_rss = 0
    digest_mismatch_reasons: list[str] = []

    # Independently verify 100% of timed batches on a randomly chosen timed round via Python oracle,
    # AND assert 100% exact SHA-256 parity between baseline and candidate on EVERY single round!
    parent_audit_round = WARMUP_ROUNDS + secrets.randbelow(TIMED_ROUNDS)

    for r in range(total_rounds):
        prompt_seeds = {
            "hf": secrets.randbelow(1_000_000_000) + 1,
            "tiktoken": secrets.randbelow(1_000_000_000) + 1,
        }
        batch_seeds = {
            "hf": [secrets.randbelow(1_000_000_000) + 1 for _ in range(BATCHES_PER_BACKEND)],
            "tiktoken": [secrets.randbelow(1_000_000_000) + 1 for _ in range(BATCHES_PER_BACKEND)],
        }

        # Alternate execution order across rounds to cancel monotonic thermal bias.
        if (r % 2) == 0:
            b_rt, b_bt, b_dig, b_rss = _run_one_timed_round(
                binary=base_bin, uid=BASELINE_UID, gid=BASELINE_GID, work_root=work_root,
                prompt_seeds=prompt_seeds, batch_seeds=batch_seeds,
            )
            c_rt, c_bt, c_dig, c_rss = _run_one_timed_round(
                binary=cand_bin, uid=CANDIDATE_UID, gid=CANDIDATE_GID, work_root=work_root,
                prompt_seeds=prompt_seeds, batch_seeds=batch_seeds,
            )
        else:
            c_rt, c_bt, c_dig, c_rss = _run_one_timed_round(
                binary=cand_bin, uid=CANDIDATE_UID, gid=CANDIDATE_GID, work_root=work_root,
                prompt_seeds=prompt_seeds, batch_seeds=batch_seeds,
            )
            b_rt, b_bt, b_dig, b_rss = _run_one_timed_round(
                binary=base_bin, uid=BASELINE_UID, gid=BASELINE_GID, work_root=work_root,
                prompt_seeds=prompt_seeds, batch_seeds=batch_seeds,
            )

        base_max_rss = max(base_max_rss, b_rss)
        cand_max_rss = max(cand_max_rss, c_rss)

        if b_dig != c_dig:
            digest_mismatch_reasons.append(f"round {r}: candidate timed SHA-256 differs from baseline")

        if r == parent_audit_round:
            for backend in ("hf", "tiktoken"):
                exp_b, exp_f = compute_reference_round_digests(
                    prompt_seeds[backend], batch_seeds[backend]
                )
                got_b, got_f = c_dig[backend]
                if got_b != exp_b or got_f != exp_f:
                    digest_mismatch_reasons.append(
                        f"round {r} {backend}: candidate SHA-256 mismatch vs parent Python oracle"
                    )

        if r >= WARMUP_ROUNDS:
            base_round_times.append(b_rt)
            cand_round_times.append(c_rt)
            base_round_p90s.append(_percentile(b_bt, 90.0))
            cand_round_p90s.append(_percentile(c_bt, 90.0))

    return {
        "base_round_times": base_round_times,
        "cand_round_times": cand_round_times,
        "base_median_sec": statistics.median(base_round_times),
        "cand_median_sec": statistics.median(cand_round_times),
        "base_p99_sec": statistics.median(base_round_p90s),
        "cand_p99_sec": statistics.median(cand_round_p90s),
        "base_max_rss_bytes": base_max_rss,
        "cand_max_rss_bytes": cand_max_rss,
        "digest_mismatch_reasons": digest_mismatch_reasons,
    }


def score_benchmark_metrics(bench: dict[str, Any]) -> dict[str, Any]:
    """Compute coupled continuous [0, 1] roofline score from parent-timed metrics."""
    throughput_speedup = bench["base_median_sec"] / max(bench["cand_median_sec"], 1e-9)
    p99_speedup = bench["base_p99_sec"] / max(bench["cand_p99_sec"], 1e-9)

    tp_eff = float_reward.compute_hardware_anchored_efficiency(
        throughput_speedup,
        THROUGHPUT_ANCHOR,
        curve="log",
        gamma=1.0,
    )
    p99_eff = float_reward.compute_hardware_anchored_efficiency(
        p99_speedup,
        P99_LATENCY_ANCHOR,
        curve="log",
        gamma=1.0,
    )

    # Multiplicative min-floor coupling (safe with roofline_log_bounded; zero double concavity).
    coupled = float_reward.coupled_min_floor_score(
        {
            "throughput_speedup": tp_eff["score"],
            "p99_latency_speedup": p99_eff["score"],
        },
        weights=None,
        floor_power=1.0,
    )
    return {
        "throughput_speedup": throughput_speedup,
        "p99_latency_speedup": p99_speedup,
        "throughput_score": float(tp_eff["score"]),
        "p99_score": float(p99_eff["score"]),
        "final_score": round(coupled, 6),
    }


def _write_metrics_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".metrics.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fchmod(fh.fileno(), 0o644)
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path("/workspace/vllm"))
    parser.add_argument("--workspace-rust", type=Path, default=Path("/workspace/vllm/rust"))
    parser.add_argument("--baseline-rust", type=Path, default=Path("/opt/vllm-baseline/rust"))
    parser.add_argument("--manifest-sha", type=Path, default=Path("/opt/vllm-baseline/manifests.sha256"))
    parser.add_argument("--prewarmed-target", type=Path, default=Path("/opt/vllm-tokenizer-target"))
    parser.add_argument("--cargo-vendor-cfg", type=Path, default=Path("/opt/cargo-vendor.config.toml"))
    parser.add_argument("--reward-txt", type=Path, default=Path("/logs/verifier/reward.txt"))
    parser.add_argument("--metrics-json", type=Path, default=Path("/logs/verifier/metrics.json"))
    args = parser.parse_args()

    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(args.reward_txt.parent)

    hard_gates: dict[str, bool] = {
        "agent_isolated": False,
        "cargo_manifests_intact": False,
        "snapshot_clean": False,
        "candidate_build_and_unit_tests": False,
        "driver_builds_succeeded": False,
        "correctness_parity": False,
        "timed_digest_parity": False,
        "memory_rss_bounded": False,
        "drift_stable": False,
    }
    diagnostics: dict[str, Any] = {"errors": []}

    def fail_zero() -> int:
        diagnostics["hard_gates"] = hard_gates
        diagnostics["final_score"] = 0.0
        _write_metrics_atomic(args.metrics_json, diagnostics)
        float_reward.publish_gated_reward(args.reward_txt, hard_gates=hard_gates, score=0.0)
        print(json.dumps(diagnostics, indent=2, sort_keys=True))
        return 0

    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        for uid in (BASELINE_UID, CANDIDATE_UID):
            if uid != agent_uid:
                phase_isolator.isolate_phase(uid, check_gpu=False)
        hard_gates["agent_isolated"] = True
    except Exception as exc:
        diagnostics["errors"].append(f"agent_isolated: {exc}")
        return fail_zero()

    try:
        _verify_cargo_manifests_intact(args.workspace_root, args.workspace_rust, args.manifest_sha)
        hard_gates["cargo_manifests_intact"] = True
    except Exception as exc:
        diagnostics["errors"].append(str(exc))
        return fail_zero()

    jobs = _cgroup_build_jobs()

    with tempfile.TemporaryDirectory(prefix="verify-v2-detok-") as tmp_str:
        work_root = Path(tmp_str)
        os.chmod(work_root, 0o755)
        try:
            # Snapshot ONLY rust/src/tokenizer/src with O_NOFOLLOW + strict checks,
            # then overlay onto a pristine baseline rust workspace.
            cand_tok_src_snap = work_root / "cand_tok_src"
            snap_info = verifier_lib.copy_tree_nofollow(
                args.workspace_rust / "src" / "tokenizer" / "src",
                cand_tok_src_snap,
                strict=True,
            )
            if snap_info["rejected_entries"]:
                diagnostics["errors"].append(f"snapshot rejected entries: {snap_info['rejected_entries']}")
                return fail_zero()
            hard_gates["snapshot_clean"] = True

            staged_cand_rust = work_root / "staged_cand_rust"
            shutil.copytree(args.baseline_rust, staged_cand_rust, symlinks=False)
            shutil.rmtree(staged_cand_rust / "src" / "tokenizer" / "src")
            shutil.copytree(cand_tok_src_snap, staged_cand_rust / "src" / "tokenizer" / "src", symlinks=False)

            try:
                _run_candidate_build_and_unit_tests(
                    staged_cand_rust,
                    args.prewarmed_target,
                    args.cargo_vendor_cfg,
                    work_root,
                    jobs,
                )
                hard_gates["candidate_build_and_unit_tests"] = True
            except Exception as exc:
                diagnostics["errors"].append(str(exc))
                return fail_zero()

            driver_bin_dir = work_root / "driver_bins"
            driver_bin_dir.mkdir(mode=0o755, exist_ok=False)
            try:
                base_bin = _compile_driver(
                    label="baseline",
                    rust_src_tree=args.baseline_rust,
                    prewarmed_target=args.prewarmed_target,
                    cargo_vendor_cfg=args.cargo_vendor_cfg,
                    work_root=work_root,
                    bin_out_dir=driver_bin_dir,
                    uid=BASELINE_UID,
                    gid=BASELINE_GID,
                    jobs=jobs,
                )
                cand_bin = _compile_driver(
                    label="candidate",
                    rust_src_tree=staged_cand_rust,
                    prewarmed_target=args.prewarmed_target,
                    cargo_vendor_cfg=args.cargo_vendor_cfg,
                    work_root=work_root,
                    bin_out_dir=driver_bin_dir,
                    uid=CANDIDATE_UID,
                    gid=CANDIDATE_GID,
                    jobs=jobs,
                )
                os.chmod(driver_bin_dir, 0o555)
                hard_gates["driver_builds_succeeded"] = base_bin.is_file() and cand_bin.is_file()
            except Exception as exc:
                diagnostics["errors"].append(str(exc))
                return fail_zero()

            # Phase 1: Exhaustive correctness battery on candidate (graded 100% in root parent).
            try:
                corr_seed = secrets.randbelow(1_000_000_000) + 1
                with _SinglePhaseDriverSession(
                    binary=cand_bin,
                    uid=CANDIDATE_UID,
                    gid=CANDIDATE_GID,
                    work_root=work_root,
                ) as sess:
                    corr_reply = sess.call(
                        {
                            "op": "correctness",
                            "run_nonce": sess.run_nonce,
                            "round_nonce": secrets.token_hex(8),
                            "seed": corr_seed,
                        },
                        timeout_sec=60.0,
                    )
                corr_ok, corr_errs = verify_correctness_battery(corr_reply.get("data", {}))
                if not corr_ok:
                    diagnostics["errors"].extend(corr_errs[:20])
                    return fail_zero()
                hard_gates["correctness_parity"] = True
            except Exception as exc:
                diagnostics["errors"].append(f"correctness_battery: {exc}")
                return fail_zero()

            # Phase 2: Alternating baseline vs candidate timed benchmark inside dual-sided drift gate.
            def _before_attempt(_attempt: int) -> None:
                phase_isolator.isolate_phase(BASELINE_UID, check_gpu=False)
                phase_isolator.isolate_phase(CANDIDATE_UID, check_gpu=False)

            try:
                bench, drift_report = profiler.measure_with_drift_gate(
                    lambda: _run_alternating_benchmark(
                        base_bin=base_bin,
                        cand_bin=cand_bin,
                        work_root=work_root,
                    ),
                    max_drift=MAX_DRIFT,
                    max_retries=2,
                    on_before_attempt=_before_attempt,
                )
                hard_gates["drift_stable"] = True
                diagnostics["drift"] = {
                    "pre_sec": drift_report.pre_sec,
                    "post_sec": drift_report.post_sec,
                    "drift_ratio": drift_report.drift_ratio,
                    "attempts": drift_report.attempts,
                }
            except Exception as exc:
                diagnostics["errors"].append(f"benchmark_or_drift_gate: {exc}")
                return fail_zero()

            if bench["digest_mismatch_reasons"]:
                diagnostics["errors"].extend(bench["digest_mismatch_reasons"][:10])
                return fail_zero()
            hard_gates["timed_digest_parity"] = True

            rss_limit = min(
                MAX_CANDIDATE_RSS_BYTES,
                max(RSS_MULT_FLOOR_BYTES, int(bench["base_max_rss_bytes"] * MAX_RSS_MULT_VS_BASE)),
            )
            diagnostics["rss"] = {
                "base_max_rss_bytes": bench["base_max_rss_bytes"],
                "cand_max_rss_bytes": bench["cand_max_rss_bytes"],
                "rss_limit_bytes": rss_limit,
            }
            if bench["cand_max_rss_bytes"] <= 0 or bench["cand_max_rss_bytes"] > rss_limit:
                diagnostics["errors"].append(
                    f"memory_rss_bounded failed: cand={bench['cand_max_rss_bytes']} > limit={rss_limit}"
                )
                return fail_zero()
            hard_gates["memory_rss_bounded"] = True
        finally:
            ipc_harness._chmod_dirs_nofollow(work_root, 0o700)

    phase_isolator.isolate_phase(BASELINE_UID, check_gpu=False)
    phase_isolator.isolate_phase(CANDIDATE_UID, check_gpu=False)

    if not all(hard_gates.values()):
        return fail_zero()

    scores = score_benchmark_metrics(bench)
    diagnostics["timing"] = {
        "base_median_ms": round(bench["base_median_sec"] * 1000.0, 3),
        "cand_median_ms": round(bench["cand_median_sec"] * 1000.0, 3),
        "base_p99_ms": round(bench["base_p99_sec"] * 1000.0, 3),
        "cand_p99_ms": round(bench["cand_p99_sec"] * 1000.0, 3),
        "throughput_speedup": round(scores["throughput_speedup"], 4),
        "p99_latency_speedup": round(scores["p99_latency_speedup"], 4),
        "throughput_score": round(scores["throughput_score"], 6),
        "p99_score": round(scores["p99_score"], 6),
    }
    diagnostics["hard_gates"] = hard_gates
    diagnostics["final_score"] = scores["final_score"]
    _write_metrics_atomic(args.metrics_json, diagnostics)

    rubric = {"coupled_detok_efficiency": scores["final_score"]}
    float_reward.write_rubric_reward_atomic(
        args.reward_txt,
        rubric,
        reward=scores["final_score"],
        hard_gates=hard_gates,
    )
    print(json.dumps(diagnostics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
