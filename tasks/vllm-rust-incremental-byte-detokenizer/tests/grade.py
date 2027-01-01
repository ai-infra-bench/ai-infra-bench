#!/usr/bin/env python3
"""Trusted root-parent Verify v2 grader for vLLM incremental byte-level detokenizer.

Security & measurement architecture:
- Runs strictly as root; candidate Rust code is NEVER compiled or executed as root.
- Verifies the build-time root-owned Rust toolchain SHA-256 manifest, root ownership,
  and non-writability (`mode & 0o022 == 0`) along `/usr/local/cargo`, `/usr/local/rustup`,
  pinned toolchain `bin/`/`lib/`, ancestors, and manifest file (`toolchain_intact` gate).
- Invokes pinned `cargo` and `rustc` by verified absolute paths with explicit
  `RUSTUP_TOOLCHAIN` and `RUSTC`, and uses absolute paths (`/usr/bin/setpriv`, `/bin/cp`,
  `/bin/chown`, `/usr/bin/env`) for all root-executed helpers.
- Logs `rustc -Vv` for all 3 verifier builds (baseline driver, candidate driver, candidate
  unit tests) and verifies compiler parity against the build-time manifest.
- Verifies every `Cargo.toml`, `Cargo.lock`, and `build.rs` under `/workspace/vllm/rust`
  against the immutable root-only SHA-256 baseline manifest using `O_NOFOLLOW` opens,
  and rejects any stray manifest or `.cargo` directory anywhere under `/workspace/vllm`.
- Snapshots ONLY `rust/src/tokenizer/src` with `copy_tree_nofollow(..., strict=True)`
  into a root-owned staging directory and overlays it onto a pristine baseline tree.
- Compiles separate root-owned external observation binaries (`--release --offline --locked`)
  strictly under unprivileged UIDs 65533 (baseline) and 65534 (candidate), sweeping UIDs
  after every build.
- Runs trusted parent-graded Phase 1 correctness battery BEFORE candidate-editable library
  unit tests so parent correctness/anti-gaming gates are never short-circuited.
- Runs strictly non-overlapping alternating phases (`base`, `cand`, `noop` lower bound)
  over 128 heterogeneous bursts per backend (2048 steps x 1 preview), measuring
  per-backend throughput AND true p99 latency, real post-exec kernel `VmHWM` from
  `/proc/<pid>/status` before shutdown, parent-verified SHA-256 digests, a 5% fail-closed
  dual-sided drift gate (`MAX_DRIFT = 0.05`), and per-backend/per-axis min-coupled scoring
  anchored to the measured no-op physical lower bound (`1.0`).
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

SETPRIV_BIN = "/usr/bin/setpriv"
ENV_BIN = "/usr/bin/env"
CP_BIN = "/bin/cp"
CHOWN_BIN = "/bin/chown"

AGENT_USER = os.environ.get("TASK_AGENT_USER", "agent")
HARNESS_RS = TESTS_DIR / "harness_driver.rs"

# Benchmark configuration (Verify v2: >= 5 timed rounds, >= 1 warmup).
# 128 heterogeneous batches/backend x 2048 steps x 1 preview keeps per-batch
# Rust decode time well above pipe-IPC overhead (noop ceiling ~6x) so true p99
# and throughput remain low-variance across shared Linux CI runners.
WARMUP_ROUNDS = 2
TIMED_ROUNDS = 7
BATCHES_PER_BACKEND = 128
STEPS_PER_BATCH = 2048
TOP_K_PREVIEWS = 1
PROMPT_LEN = 512

# Strict 5% fail-closed dual-sided hardware drift gate with >= 180 ms SHA-256 probe.
MAX_DRIFT = 0.05
DRIFT_PROBE_ITERATIONS = 700_000

# Minimum time reduction over baseline required to score > 0.0 (2% noise floor).
BASELINE_TIME_FLOOR_FACTOR = 0.98

# Post-exec kernel /proc/<pid>/status VmHWM hard cap (relative to baseline VmHWM).
MAX_CANDIDATE_VMHWM_BYTES = 256 * 1024 * 1024
MAX_VMHWM_MULT_VS_BASE = 2.0
VMHWM_HEADROOM_BYTES = 32 * 1024 * 1024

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
        self.attributions: list[list[Any]] = []
        self.emitted_attr_count = 0
        self.pending_attr_start: int | None = None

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
    profile: int,
    num_steps: int,
    top_k: int,
) -> tuple[list[int], list[int]]:
    state = (
        batch_seed
        ^ 0xD1B54A32D192ED03
        ^ ((profile * 0x9E3779B97F4A7C15) & _MASK64)
    ) & _MASK64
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
    prof = profile % 5
    while len(steps) < num_steps:
        if not queue:
            v, state = _splitmix64(state)
            r = v % 100
            if prof == 0:
                if r < 68:
                    v2, state = _splitmix64(state)
                    queue.append((256 + (v2 % 128), None))
                elif r < 85:
                    v2, state = _splitmix64(state)
                    queue.append((384 + (v2 % 28), None))
                elif r < 93:
                    queue.extend([(ID_ASCII_NI_LEAD, ID_NI_TAIL_B), (ID_NI_TAIL_B, None)])
                else:
                    v2, state = _splitmix64(state)
                    queue.append((ID_THINK_OPEN + (v2 % 4), None))
            elif prof == 1:
                if r < 82:
                    v2, state = _splitmix64(state)
                    m = v2 % 3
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
                    else:
                        queue.extend([
                            (ID_KO_STRADDLE, 0xA4),
                            (0xA4, None),
                            (ord("!"), None),
                        ])
                else:
                    v2, state = _splitmix64(state)
                    queue.append((392 + (v2 % 12), None))
            elif prof == 2:
                if r < 80:
                    v2, state = _splitmix64(state)
                    m = v2 % 3
                    if m == 0:
                        queue.extend([
                            (ID_EMOJI_LEAD, ID_CAT_TAIL),
                            (ID_ROCKET_STRADDLE, ID_FIRE_TAIL),
                            (ID_FIRE_TAIL, None),
                        ])
                    elif m == 1:
                        queue.extend([
                            (ID_CRAB_LEAD, ID_CRAB_RUST),
                            (ID_CRAB_RUST, None),
                        ])
                    else:
                        queue.extend([
                            (ID_EMOJI_LEAD, ID_CAT_TAIL),
                            (ID_CAT_TAIL, None),
                        ])
                else:
                    v2, state = _splitmix64(state)
                    queue.append((404 + (v2 % 8), None))
            elif prof == 3:
                if r < 85:
                    v2, state = _splitmix64(state)
                    m = v2 % 4
                    if m == 0:
                        queue.extend([
                            (0xC3, 0xA9),
                            (ID_EACUTE_STRADDLE, 0xA9),
                            (0xA9, None),
                        ])
                    elif m == 1:
                        queue.extend([
                            (ID_PD_LEAD, 0x80),
                            (0x80, None),
                        ])
                    elif m == 2:
                        queue.extend([
                            (ID_ASCII_NI_LEAD, ID_NI_TAIL_B),
                            (ID_NI_TAIL_B, None),
                        ])
                    else:
                        queue.extend([
                            (ID_NI_LEAD, 0xA0),
                            (ID_NI_HAO_STRADDLE, 0xBD),
                            (ID_HAO_BANG, None),
                        ])
                else:
                    v2, state = _splitmix64(state)
                    queue.append((256 + (v2 % 128), None))
            else:
                if r < 45:
                    v2, state = _splitmix64(state)
                    queue.append((ID_THINK_OPEN + (v2 % 4), None))
                elif r < 75:
                    v2, state = _splitmix64(state)
                    if (v2 & 1) == 0:
                        queue.extend([
                            (ID_KHMER_LEAD, 0x92),
                            (0x92, None),
                            (ID_IM_END, None),
                        ])
                    else:
                        queue.extend([
                            (ID_CRAB_LEAD, ID_CRAB_RUST),
                            (ID_CRAB_RUST, None),
                            (ID_EOT, None),
                        ])
                else:
                    v2, state = _splitmix64(state)
                    queue.append((256 + (v2 % 128), None))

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
    batch_specs: list[tuple[int, int]],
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
    for bseed, profile in batch_specs:
        steps, previews = _ref_generate_bench_batch(bseed, profile, STEPS_PER_BATCH, TOP_K_PREVIEWS)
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
        png = bdata.get("prompt_no_gen_after_preview")
        expected_png = {
            "previews": ["鈀", "\ufffd!", "<|im_end|>"],
            "flush_last": None,
            "flush_full": {"text": "", "attributions": []},
        }
        if png != expected_png:
            errors.append(f"{backend}.prompt_no_gen_after_preview mismatch: got {png!r}")

    hf_non = data.get("hf_non_byte")
    if not isinstance(hf_non, dict):
        errors.append("missing hf_non_byte payload")
    else:
        full_non = hf_non.get("flush_full", {})
        if full_non.get("text") != " world! 你好 Rust":
            errors.append(f"hf_non_byte text mismatch: {full_non.get('text')!r}")
        if len(full_non.get("attributions", [])) != 6:
            errors.append(f"hf_non_byte attribution count mismatch: {full_non.get('attributions')!r}")
        steps_non = hf_non.get("steps", [])
        if len(steps_non) != 6 or steps_non[4].get("previews", [None])[0] != "<|eos|>":
            errors.append("hf_non_byte special token preview regression")

    return (not errors), errors


# =============================================================================
# Security, Toolchain Integrity & Build Helpers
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


def _sha256_regular_nofollow(path: Path, *, expected_uid: int | None) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"toolchain_intact: not a regular file: {path}")
        if expected_uid is not None and st.st_uid != expected_uid:
            raise RuntimeError(
                f"toolchain_intact: owner mismatch on {path} (uid={st.st_uid}, expected={expected_uid})"
            )
        if (st.st_mode & 0o022) != 0:
            raise RuntimeError(
                f"toolchain_intact: group/other-writable file {path} (mode={oct(stat.S_IMODE(st.st_mode))})"
            )
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def _check_owned_and_not_writable(
    path: Path,
    *,
    expected_uid: int | None,
    allow_symlink: bool = False,
) -> os.stat_result:
    st = path.lstat()
    if expected_uid is not None and st.st_uid != expected_uid:
        raise RuntimeError(
            f"toolchain_intact: owner mismatch on {path} (uid={st.st_uid}, expected={expected_uid})"
        )
    if stat.S_ISLNK(st.st_mode):
        if not allow_symlink:
            raise RuntimeError(f"toolchain_intact: unexpected symlink at {path}")
        return st
    if (st.st_mode & 0o022) != 0:
        raise RuntimeError(
            f"toolchain_intact: group/other-writable path {path} (mode={oct(stat.S_IMODE(st.st_mode))})"
        )
    return st


def verify_rust_toolchain_integrity(
    manifest_path: Path,
    *,
    expected_uid: int | None = 0,
    check_ancestors: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of Rust toolchain ownership, permissions, and SHA-256 manifest.

    Verifies:
    1. Manifest file itself (via O_NOFOLLOW) is a regular file owned by `expected_uid` and not go-w.
    2. Ancestor directories (when `check_ancestors=True`) are owned by `expected_uid` and not go-w.
    3. Every directory/file under `cargo_root` and `rustup_home` is owned by `expected_uid` and
       not group- or other-writable (`mode & 0o022 == 0`).
    4. `<rustup_home>/toolchains` contains ONLY the single pinned `toolchain_name` directory.
    5. Every regular file and symlink under `hashed_dirs` (`bin/`, `lib/`, `/usr/local/cargo/bin`)
       matches the build-time manifest exactly (zero missing, zero extra, zero modified).
    """
    try:
        st_m = _check_owned_and_not_writable(manifest_path, expected_uid=expected_uid, allow_symlink=False)
    except OSError as exc:
        raise RuntimeError(f"toolchain_intact: cannot stat manifest {manifest_path}: {exc}") from exc
    if not stat.S_ISREG(st_m.st_mode):
        raise RuntimeError(f"toolchain_intact: manifest is not a regular file: {manifest_path}")

    raw_manifest = _read_regular_nofollow(manifest_path)
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"toolchain_intact: invalid manifest JSON: {exc}") from exc

    required_keys = (
        "rustup_home",
        "cargo_root",
        "toolchain_name",
        "toolchain_dir",
        "cargo_bin",
        "rustc_bin",
        "rustc_vv",
        "hashed_dirs",
        "files",
        "symlinks",
    )
    for k in required_keys:
        if k not in manifest:
            raise RuntimeError(f"toolchain_intact: manifest missing key {k!r}")

    rustup_home = Path(manifest["rustup_home"])
    cargo_root = Path(manifest["cargo_root"])
    toolchain_name = str(manifest["toolchain_name"])
    toolchain_dir = Path(manifest["toolchain_dir"])
    cargo_bin = Path(manifest["cargo_bin"])
    rustc_bin = Path(manifest["rustc_bin"])
    expected_files: dict[str, str] = dict(manifest["files"])
    expected_symlinks: dict[str, str] = dict(manifest["symlinks"])
    hashed_dirs = [Path(p) for p in manifest["hashed_dirs"]]

    if not expected_files:
        raise RuntimeError("toolchain_intact: manifest file map is empty")
    if str(cargo_bin) not in expected_files or str(rustc_bin) not in expected_files:
        raise RuntimeError("toolchain_intact: cargo_bin or rustc_bin absent from manifest files")

    if check_ancestors:
        ancestors: set[Path] = set()
        for target in (manifest_path, rustup_home, cargo_root, toolchain_dir, *hashed_dirs):
            for parent in target.parents:
                ancestors.add(parent)
        for anc in sorted(ancestors):
            st_a = _check_owned_and_not_writable(anc, expected_uid=expected_uid, allow_symlink=False)
            if not stat.S_ISDIR(st_a.st_mode):
                raise RuntimeError(f"toolchain_intact: ancestor is not a directory: {anc}")

    # Verify non-writability and root ownership across entire cargo_root and rustup_home trees.
    for tree_root in (cargo_root, rustup_home):
        if not tree_root.exists():
            raise RuntimeError(f"toolchain_intact: missing directory {tree_root}")
        st_r = _check_owned_and_not_writable(tree_root, expected_uid=expected_uid, allow_symlink=False)
        if not stat.S_ISDIR(st_r.st_mode):
            raise RuntimeError(f"toolchain_intact: {tree_root} is not a directory")
        for dirpath, dirnames, filenames in os.walk(tree_root, followlinks=False):
            dp = Path(dirpath)
            _check_owned_and_not_writable(dp, expected_uid=expected_uid, allow_symlink=False)
            for name in list(dirnames):
                child = dp / name
                st_c = _check_owned_and_not_writable(child, expected_uid=expected_uid, allow_symlink=True)
                if stat.S_ISLNK(st_c.st_mode):
                    dirnames.remove(name)
            for name in filenames:
                child = dp / name
                _check_owned_and_not_writable(child, expected_uid=expected_uid, allow_symlink=True)

    # Ensure only the single pinned toolchain directory exists under <rustup_home>/toolchains.
    toolchains_dir = rustup_home / "toolchains"
    if not toolchains_dir.is_dir():
        raise RuntimeError(f"toolchain_intact: missing toolchains dir {toolchains_dir}")
    installed_toolchains = sorted(p.name for p in toolchains_dir.iterdir())
    if installed_toolchains != [toolchain_name]:
        raise RuntimeError(
            f"toolchain_intact: unexpected toolchains {installed_toolchains!r} (expected {[toolchain_name]!r})"
        )

    # Verify exact SHA-256 and symlink inventory across every hashed directory.
    seen_files: set[str] = set()
    seen_symlinks: set[str] = set()
    for hdir in hashed_dirs:
        if not hdir.is_dir() or hdir.is_symlink():
            raise RuntimeError(f"toolchain_intact: hashed dir missing or symlinked: {hdir}")
        for dirpath, dirnames, filenames in os.walk(hdir, followlinks=False):
            dp = Path(dirpath)
            _check_owned_and_not_writable(dp, expected_uid=expected_uid, allow_symlink=False)
            for name in list(dirnames):
                p = dp / name
                st_p = _check_owned_and_not_writable(p, expected_uid=expected_uid, allow_symlink=True)
                if stat.S_ISLNK(st_p.st_mode):
                    p_str = str(p)
                    seen_symlinks.add(p_str)
                    if p_str not in expected_symlinks:
                        raise RuntimeError(f"toolchain_intact: extra symlink {p_str}")
                    target_val = os.readlink(p)
                    if target_val != expected_symlinks[p_str]:
                        raise RuntimeError(
                            f"toolchain_intact: symlink target mismatch at {p_str}: "
                            f"{target_val!r} != {expected_symlinks[p_str]!r}"
                        )
                    dirnames.remove(name)
            for name in filenames:
                p = dp / name
                p_str = str(p)
                st_p = _check_owned_and_not_writable(p, expected_uid=expected_uid, allow_symlink=True)
                if stat.S_ISLNK(st_p.st_mode):
                    seen_symlinks.add(p_str)
                    if p_str not in expected_symlinks:
                        raise RuntimeError(f"toolchain_intact: extra symlink {p_str}")
                    target_val = os.readlink(p)
                    if target_val != expected_symlinks[p_str]:
                        raise RuntimeError(
                            f"toolchain_intact: symlink target mismatch at {p_str}: "
                            f"{target_val!r} != {expected_symlinks[p_str]!r}"
                        )
                elif stat.S_ISREG(st_p.st_mode):
                    seen_files.add(p_str)
                    if p_str not in expected_files:
                        raise RuntimeError(f"toolchain_intact: extra file {p_str}")
                    actual_sha = _sha256_regular_nofollow(p, expected_uid=expected_uid)
                    if actual_sha != expected_files[p_str]:
                        raise RuntimeError(f"toolchain_intact: sha256 mismatch at {p_str}")
                else:
                    raise RuntimeError(f"toolchain_intact: unsupported entry type at {p_str}")

    missing_files = sorted(set(expected_files.keys()) - seen_files)
    if missing_files:
        raise RuntimeError(f"toolchain_intact: missing manifest files {missing_files[:10]}")
    missing_symlinks = sorted(set(expected_symlinks.keys()) - seen_symlinks)
    if missing_symlinks:
        raise RuntimeError(f"toolchain_intact: missing manifest symlinks {missing_symlinks[:10]}")

    for exe in (cargo_bin, rustc_bin):
        if not os.access(exe, os.X_OK):
            raise RuntimeError(f"toolchain_intact: binary not executable: {exe}")

    return manifest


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
    if not os.access(SETPRIV_BIN, os.X_OK):
        raise RuntimeError(f"{SETPRIV_BIN} is required for unprivileged Rust compilation/execution")
    return [
        SETPRIV_BIN,
        f"--reuid={uid}",
        f"--regid={gid}",
        "--clear-groups",
        "--no-new-privs",
    ]


def _cargo_build_env(
    *,
    toolchain: dict[str, Any],
    cargo_home: Path,
    target_dir: Path,
    scratch_tmp: Path,
    jobs: int,
) -> list[str]:
    tc_bin_dir = str(Path(toolchain["cargo_bin"]).parent)
    clean_env = {
        "PATH": f"{tc_bin_dir}:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": str(cargo_home),
        "TMPDIR": str(scratch_tmp),
        "RUSTUP_HOME": str(toolchain["rustup_home"]),
        "RUSTUP_TOOLCHAIN": str(toolchain["toolchain_name"]),
        "RUSTC": str(toolchain["rustc_bin"]),
        "CARGO_HOME": str(cargo_home),
        "CARGO_TARGET_DIR": str(target_dir),
        "CARGO_BUILD_JOBS": str(jobs),
        "CARGO_INCREMENTAL": "0",
        "CARGO_NET_OFFLINE": "true",
    }
    return [ENV_BIN, "-i", *(f"{k}={v}" for k, v in sorted(clean_env.items()))]


def _probe_rustc_vv(
    *,
    uid: int,
    gid: int,
    env_cmd: list[str],
    toolchain: dict[str, Any],
    cwd: Path,
) -> str:
    proc = subprocess.run(
        [*_setpriv_prefix(uid, gid), *env_cmd, str(toolchain["rustc_bin"]), "-Vv"],
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=False,
    )
    phase_isolator.isolate_phase(uid, check_gpu=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rustc -Vv failed rc={proc.returncode}: {proc.stderr[-500:]}")
    out = proc.stdout.strip()
    if out != str(toolchain["rustc_vv"]).strip():
        raise RuntimeError(
            f"compiler parity mismatch: got {out!r}, expected {toolchain['rustc_vv']!r}"
        )
    return out


def _run_candidate_unit_tests(
    staged_rust: Path,
    prewarmed_target: Path,
    cargo_vendor_cfg: Path,
    toolchain: dict[str, Any],
    work_root: Path,
    jobs: int,
) -> str:
    """Run candidate vllm-tokenizer unit tests strictly unprivileged offline with --locked."""
    build_root = Path(tempfile.mkdtemp(prefix="cand-ut-", dir=work_root))
    try:
        ws = build_root / "rust"
        shutil.copytree(staged_rust, ws, symlinks=False)
        target_dir = build_root / "target"
        subprocess.run(
            [CP_BIN, "-a", "--reflink=auto", str(prewarmed_target), str(target_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        cargo_home = build_root / "cargo-home"
        cargo_home.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cargo_vendor_cfg, cargo_home / "config.toml")
        scratch_tmp = build_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run([CHOWN_BIN, "-hR", f"{CANDIDATE_UID}:{CANDIDATE_GID}", str(build_root)], check=True)

        env_cmd = _cargo_build_env(
            toolchain=toolchain,
            cargo_home=cargo_home,
            target_dir=target_dir,
            scratch_tmp=scratch_tmp,
            jobs=jobs,
        )
        rustc_vv = _probe_rustc_vv(
            uid=CANDIDATE_UID,
            gid=CANDIDATE_GID,
            env_cmd=env_cmd,
            toolchain=toolchain,
            cwd=ws,
        )
        cargo_bin = str(toolchain["cargo_bin"])
        proc = subprocess.run(
            [
                *_setpriv_prefix(CANDIDATE_UID, CANDIDATE_GID),
                *env_cmd,
                cargo_bin,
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
                f"candidate cargo test failed rc={proc.returncode}:\n{proc.stderr[-1500:]}"
            )
        return rustc_vv
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


def _compile_driver(
    *,
    label: str,
    rust_src_tree: Path,
    prewarmed_target: Path,
    cargo_vendor_cfg: Path,
    toolchain: dict[str, Any],
    work_root: Path,
    bin_out_dir: Path,
    uid: int,
    gid: int,
    jobs: int,
) -> tuple[Path, str]:
    """Compile external observation driver offline with --release --offline --locked."""
    build_root = Path(tempfile.mkdtemp(prefix=f"drv-bld-{label}-", dir=work_root))
    try:
        ws = build_root / "rust"
        shutil.copytree(rust_src_tree, ws, symlinks=False)
        examples_dir = ws / "src" / "tokenizer" / "examples"
        examples_dir.mkdir(parents=True, exist_ok=True)
        driver_rs = examples_dir / "verifier_detok_runner.rs"
        shutil.copyfile(HARNESS_RS, driver_rs)
        os.chmod(driver_rs, 0o644)

        target_dir = build_root / "target"
        subprocess.run(
            [CP_BIN, "-a", "--reflink=auto", str(prewarmed_target), str(target_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        cargo_home = build_root / "cargo-home"
        cargo_home.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cargo_vendor_cfg, cargo_home / "config.toml")
        scratch_tmp = build_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run([CHOWN_BIN, "-hR", f"{uid}:{gid}", str(build_root)], check=True)

        env_cmd = _cargo_build_env(
            toolchain=toolchain,
            cargo_home=cargo_home,
            target_dir=target_dir,
            scratch_tmp=scratch_tmp,
            jobs=jobs,
        )
        rustc_vv = _probe_rustc_vv(
            uid=uid,
            gid=gid,
            env_cmd=env_cmd,
            toolchain=toolchain,
            cwd=ws,
        )
        proc = subprocess.run(
            [
                *_setpriv_prefix(uid, gid),
                *env_cmd,
                str(toolchain["cargo_bin"]),
                "build",
                "--release",
                "--offline",
                "--locked",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "-p",
                "vllm-tokenizer",
                "--example",
                "verifier_detok_runner",
                "-j",
                str(jobs),
            ],
            cwd=str(ws),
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
        built_bin = target_dir / "release" / "examples" / "verifier_detok_runner"
        raw_bin = _read_regular_nofollow(built_bin)
        out_bin = bin_out_dir / f"harness_driver_{label}"
        out_bin.write_bytes(raw_bin)
        os.chown(out_bin, 0, 0)
        os.chmod(out_bin, 0o555)
        return out_bin, rustc_vv
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


# =============================================================================
# Non-Overlapping Single-Phase Worker Session (Kernel Post-Exec /proc VmHWM)
# =============================================================================

def _read_proc_vmhwm_bytes(pid: int) -> int:
    """Read kernel-authoritative post-exec VmHWM directly from /proc/<pid>/status."""
    status_path = Path(f"/proc/{pid}/status")
    text = status_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                val = int(parts[1])
                unit = parts[2].lower() if len(parts) >= 3 else "kb"
                if unit == "kb":
                    return val * 1024
                if unit == "mb":
                    return val * 1024 * 1024
                if unit == "b":
                    return val
    raise RuntimeError(f"VmHWM entry not found in {status_path}")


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
        self.vmhwm_bytes: int = 0

    def __enter__(self) -> _SinglePhaseDriverSession:
        phase_isolator.isolate_phase(self.uid, check_gpu=False)
        cmd_r, cmd_w = ipc_harness.create_cloexec_pipe()
        obs_r, obs_w = ipc_harness.create_cloexec_pipe()
        clean_env = [
            ENV_BIN,
            "-i",
            "PATH=/usr/sbin:/usr/bin:/sbin:/bin",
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

    def sample_vmhwm(self) -> int:
        if self.proc is not None and self.proc.poll() is None:
            hwm = _read_proc_vmhwm_bytes(self.proc.pid)
            self.vmhwm_bytes = max(self.vmhwm_bytes, hwm)
        return self.vmhwm_bytes

    def close(self) -> int:
        try:
            # Capture kernel-authoritative post-exec VmHWM BEFORE instructing child to exit.
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.sample_vmhwm()
                except Exception:
                    pass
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
                try:
                    self.proc.wait(timeout=10.0)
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
        return self.vmhwm_bytes

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _run_one_timed_round(
    *,
    binary: Path,
    uid: int,
    gid: int,
    work_root: Path,
    prompt_seeds: dict[str, int],
    batch_specs: dict[str, list[tuple[int, int]]],
    noop_mode: bool = False,
) -> tuple[dict[str, float], dict[str, list[float]], dict[str, tuple[list[str], str]], int]:
    """Execute one isolated non-overlapping round, timing ONLY bench_batch RPCs in root parent."""
    backend_totals: dict[str, float] = {}
    backend_latencies: dict[str, list[float]] = {}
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
                    "backend": "noop" if noop_mode else backend,
                    "prompt_seed": prompt_seeds[backend],
                    "prompt_len": PROMPT_LEN,
                    "skip_special": True,
                    "min_bytes": 0,
                },
                timeout_sec=30.0,
            )
            b_digests: list[str] = []
            latencies: list[float] = []
            b_total = 0.0
            for bseed, profile in batch_specs[backend]:
                bn = secrets.token_hex(8)
                t0 = time.perf_counter()
                reply = sess.call(
                    {
                        "op": "bench_batch",
                        "run_nonce": sess.run_nonce,
                        "round_nonce": bn,
                        "batch_seed": bseed,
                        "profile": profile,
                        "num_steps": STEPS_PER_BATCH,
                        "top_k": TOP_K_PREVIEWS,
                    },
                    timeout_sec=60.0,
                )
                dt = time.perf_counter() - t0
                b_total += dt
                latencies.append(dt)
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
            sess.sample_vmhwm()
            backend_totals[backend] = b_total
            backend_latencies[backend] = latencies
            digests[backend] = (b_digests, str(frep["sha256"]))
    return backend_totals, backend_latencies, digests, sess.vmhwm_bytes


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


def _build_round_batch_specs() -> list[tuple[int, int]]:
    """Build BATCHES_PER_BACKEND shuffled heterogeneous (seed, profile) specs."""
    # Profile mix: 15% mixed ASCII (0), 30% 3-byte CJK/Khmer straddle (1),
    # 25% 4-byte emoji straddle (2), 20% rapid multi-byte boundary burst (3),
    # 10% special/added-token flush interleave (4).
    profiles: list[int] = []
    for idx in range(BATCHES_PER_BACKEND):
        rem = idx % 20
        if rem < 3:
            profiles.append(0)
        elif rem < 9:
            profiles.append(1)
        elif rem < 14:
            profiles.append(2)
        elif rem < 18:
            profiles.append(3)
        else:
            profiles.append(4)
    # Fisher-Yates shuffle using CSPRNG so batch order is unpredictable each round.
    for i in range(len(profiles) - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        profiles[i], profiles[j] = profiles[j], profiles[i]
    return [(secrets.randbelow(1_000_000_000) + 1, p) for p in profiles]


def _run_alternating_benchmark(
    *,
    base_bin: Path,
    cand_bin: Path,
    work_root: Path,
) -> dict[str, Any]:
    """Run WARMUP_ROUNDS + TIMED_ROUNDS non-overlapping alternating base/cand/noop phases."""
    total_rounds = WARMUP_ROUNDS + TIMED_ROUNDS
    backends = ("hf", "tiktoken")
    base_totals: dict[str, list[float]] = {b: [] for b in backends}
    cand_totals: dict[str, list[float]] = {b: [] for b in backends}
    noop_totals: dict[str, list[float]] = {b: [] for b in backends}
    base_p99s: dict[str, list[float]] = {b: [] for b in backends}
    cand_p99s: dict[str, list[float]] = {b: [] for b in backends}
    noop_p99s: dict[str, list[float]] = {b: [] for b in backends}
    base_all_lats: dict[str, list[float]] = {b: [] for b in backends}
    cand_all_lats: dict[str, list[float]] = {b: [] for b in backends}
    noop_all_lats: dict[str, list[float]] = {b: [] for b in backends}

    base_max_vmhwm = 0
    cand_max_vmhwm = 0
    digest_mismatch_reasons: list[str] = []

    parent_audit_round = WARMUP_ROUNDS + secrets.randbelow(TIMED_ROUNDS)

    for r in range(total_rounds):
        prompt_seeds = {
            "hf": secrets.randbelow(1_000_000_000) + 1,
            "tiktoken": secrets.randbelow(1_000_000_000) + 1,
        }
        batch_specs = {
            "hf": _build_round_batch_specs(),
            "tiktoken": _build_round_batch_specs(),
        }

        order = ("base", "cand", "noop")
        rot = r % 3
        phase_order = order[rot:] + order[:rot]

        results: dict[str, tuple[dict[str, float], dict[str, list[float]], dict[str, tuple[list[str], str]], int]] = {}
        for phase in phase_order:
            if phase == "base":
                results["base"] = _run_one_timed_round(
                    binary=base_bin,
                    uid=BASELINE_UID,
                    gid=BASELINE_GID,
                    work_root=work_root,
                    prompt_seeds=prompt_seeds,
                    batch_specs=batch_specs,
                    noop_mode=False,
                )
            elif phase == "cand":
                results["cand"] = _run_one_timed_round(
                    binary=cand_bin,
                    uid=CANDIDATE_UID,
                    gid=CANDIDATE_GID,
                    work_root=work_root,
                    prompt_seeds=prompt_seeds,
                    batch_specs=batch_specs,
                    noop_mode=False,
                )
            else:
                results["noop"] = _run_one_timed_round(
                    binary=base_bin,
                    uid=BASELINE_UID,
                    gid=BASELINE_GID,
                    work_root=work_root,
                    prompt_seeds=prompt_seeds,
                    batch_specs=batch_specs,
                    noop_mode=True,
                )

        b_tot, b_lat, b_dig, b_hwm = results["base"]
        c_tot, c_lat, c_dig, c_hwm = results["cand"]
        n_tot, n_lat, _n_dig, _n_hwm = results["noop"]

        base_max_vmhwm = max(base_max_vmhwm, b_hwm)
        cand_max_vmhwm = max(cand_max_vmhwm, c_hwm)

        if b_dig != c_dig:
            digest_mismatch_reasons.append(f"round {r}: candidate timed SHA-256 differs from baseline")

        if r == parent_audit_round:
            for backend in backends:
                exp_b, exp_f = compute_reference_round_digests(
                    prompt_seeds[backend], batch_specs[backend]
                )
                got_b, got_f = c_dig[backend]
                if got_b != exp_b or got_f != exp_f:
                    digest_mismatch_reasons.append(
                        f"round {r} {backend}: candidate SHA-256 mismatch vs parent Python oracle"
                    )

        if r >= WARMUP_ROUNDS:
            for backend in backends:
                base_totals[backend].append(b_tot[backend])
                cand_totals[backend].append(c_tot[backend])
                noop_totals[backend].append(n_tot[backend])
                base_p99s[backend].append(_percentile(b_lat[backend], 99.0))
                cand_p99s[backend].append(_percentile(c_lat[backend], 99.0))
                noop_p99s[backend].append(_percentile(n_lat[backend], 99.0))
                base_all_lats[backend].extend(b_lat[backend])
                cand_all_lats[backend].extend(c_lat[backend])
                noop_all_lats[backend].extend(n_lat[backend])

    per_backend: dict[str, Any] = {}
    for backend in backends:
        per_backend[backend] = {
            "base_total_sec": statistics.median(base_totals[backend]),
            "cand_total_sec": statistics.median(cand_totals[backend]),
            "noop_total_sec": statistics.median(noop_totals[backend]),
            "base_p99_sec": _percentile(base_all_lats[backend], 99.0),
            "cand_p99_sec": _percentile(cand_all_lats[backend], 99.0),
            "noop_p99_sec": _percentile(noop_all_lats[backend], 99.0),
            "base_round_totals": base_totals[backend],
            "cand_round_totals": cand_totals[backend],
            "noop_round_totals": noop_totals[backend],
            "base_round_p99s": base_p99s[backend],
            "cand_round_p99s": cand_p99s[backend],
            "noop_round_p99s": noop_p99s[backend],
        }

    return {
        "per_backend": per_backend,
        "base_max_vmhwm_bytes": base_max_vmhwm,
        "cand_max_vmhwm_bytes": cand_max_vmhwm,
        "digest_mismatch_reasons": digest_mismatch_reasons,
    }


def score_benchmark_metrics(bench: dict[str, Any]) -> dict[str, Any]:
    """Compute per-backend, per-axis scores anchored to the measured no-op lower bound.

    For each backend (`hf`, `tiktoken`) and each axis (`throughput`, `p99`):
    - Baseline noise floor = `0.98 * t_base` -> 0.0
    - Measured physical lower bound = `t_noop` -> 1.0
    - Linear reducible-time efficiency `HardwareAnchor(..., higher_is_better=False)`
    - Coupled across `(throughput, p99)` per backend and `(hf, tiktoken)` via
      `coupled_geometric_score` (zero on any zero axis; linear-only, no double concavity)
    """
    per_backend_scores: dict[str, Any] = {}
    all_axes: dict[str, float] = {}

    for backend in ("hf", "tiktoken"):
        bm = bench["per_backend"][backend]
        base_tot = float(bm["base_total_sec"])
        cand_tot = float(bm["cand_total_sec"])
        noop_tot = float(bm["noop_total_sec"])
        base_p99 = float(bm["base_p99_sec"])
        cand_p99 = float(bm["cand_p99_sec"])
        noop_p99 = float(bm["noop_p99_sec"])

        tot_floor = base_tot * BASELINE_TIME_FLOOR_FACTOR
        p99_floor = base_p99 * BASELINE_TIME_FLOOR_FACTOR
        if noop_tot >= tot_floor:
            raise RuntimeError(
                f"invalid measured noop lower bound on {backend} throughput: "
                f"noop={noop_tot:.6f}s >= floor={tot_floor:.6f}s"
            )
        if noop_p99 >= p99_floor:
            raise RuntimeError(
                f"invalid measured noop lower bound on {backend} p99: "
                f"noop={noop_p99:.6f}s >= floor={p99_floor:.6f}s"
            )

        tp_anchor = float_reward.HardwareAnchor(
            hardware_id=f"vllm-rust-detok-{backend}-throughput",
            baseline_metric=tot_floor,
            roofline_metric=noop_tot,
            higher_is_better=False,
            metric_unit="seconds",
        )
        p99_anchor = float_reward.HardwareAnchor(
            hardware_id=f"vllm-rust-detok-{backend}-p99",
            baseline_metric=p99_floor,
            roofline_metric=noop_p99,
            higher_is_better=False,
            metric_unit="seconds",
        )

        tp_eff = float_reward.compute_hardware_anchored_efficiency(
            cand_tot, tp_anchor, curve="linear"
        )
        p99_eff = float_reward.compute_hardware_anchored_efficiency(
            cand_p99, p99_anchor, curve="linear"
        )

        b_score = float_reward.coupled_geometric_score(
            {
                "throughput": tp_eff["score"],
                "p99": p99_eff["score"],
            },
            weights={"throughput": 0.65, "p99": 0.35},
            axis_curves={"throughput": "linear", "p99": "linear"},
        )
        all_axes[f"{backend}_throughput"] = tp_eff["score"]
        all_axes[f"{backend}_p99"] = p99_eff["score"]
        per_backend_scores[backend] = {
            "base_total_ms": round(base_tot * 1000.0, 3),
            "cand_total_ms": round(cand_tot * 1000.0, 3),
            "noop_total_ms": round(noop_tot * 1000.0, 3),
            "base_p99_ms": round(base_p99 * 1000.0, 4),
            "cand_p99_ms": round(cand_p99 * 1000.0, 4),
            "noop_p99_ms": round(noop_p99 * 1000.0, 4),
            "throughput_speedup": round(base_tot / max(cand_tot, 1e-9), 4),
            "p99_speedup": round(base_p99 / max(cand_p99, 1e-9), 4),
            "noop_ceiling_tp_speedup": round(base_tot / max(noop_tot, 1e-9), 4),
            "noop_ceiling_p99_speedup": round(base_p99 / max(noop_p99, 1e-9), 4),
            "throughput_score": round(float(tp_eff["score"]), 6),
            "p99_score": round(float(p99_eff["score"]), 6),
            "backend_score": round(b_score, 6),
        }

    final_coupled = float_reward.coupled_geometric_score(
        all_axes,
        weights={
            "hf_throughput": 0.325,
            "hf_p99": 0.175,
            "tiktoken_throughput": 0.325,
            "tiktoken_p99": 0.175,
        },
        axis_curves={k: "linear" for k in all_axes},
    )
    return {
        "per_backend": per_backend_scores,
        "final_score": round(final_coupled, 6),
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
    parser.add_argument(
        "--toolchain-manifest",
        type=Path,
        default=Path("/opt/vllm-rust-toolchain-manifest.json"),
    )
    parser.add_argument("--prewarmed-target", type=Path, default=Path("/opt/vllm-tokenizer-target"))
    parser.add_argument("--cargo-vendor-cfg", type=Path, default=Path("/opt/cargo-vendor.config.toml"))
    parser.add_argument("--reward-txt", type=Path, default=Path("/logs/verifier/reward.txt"))
    parser.add_argument("--metrics-json", type=Path, default=Path("/logs/verifier/metrics.json"))
    args = parser.parse_args()

    if os.geteuid() != 0:
        raise RuntimeError("grade.py must execute as root")

    verifier_lib.sanitize_verifier_log_dir(args.reward_txt.parent)

    hard_gates: dict[str, bool] = {
        "toolchain_intact": False,
        "agent_isolated": False,
        "cargo_manifests_intact": False,
        "snapshot_clean": False,
        "driver_builds_succeeded": False,
        "correctness_parity": False,
        "candidate_unit_tests": False,
        "drift_stable": False,
        "timed_digest_parity": False,
        "memory_rss_bounded": False,
    }
    diagnostics: dict[str, Any] = {
        "errors": [],
        "first_failing_gate": None,
        "compiler_versions": {},
    }

    def fail_zero(failing_gate: str) -> int:
        if diagnostics["first_failing_gate"] is None:
            diagnostics["first_failing_gate"] = failing_gate
        diagnostics["hard_gates"] = hard_gates
        diagnostics["final_score"] = 0.0
        _write_metrics_atomic(args.metrics_json, diagnostics)
        float_reward.publish_gated_reward(args.reward_txt, hard_gates=hard_gates, score=0.0)
        print(json.dumps(diagnostics, indent=2, sort_keys=True))
        return 0

    try:
        toolchain = verify_rust_toolchain_integrity(
            args.toolchain_manifest,
            expected_uid=0,
            check_ancestors=True,
        )
        hard_gates["toolchain_intact"] = True
        diagnostics["toolchain"] = {
            "toolchain_name": toolchain["toolchain_name"],
            "cargo_bin": toolchain["cargo_bin"],
            "rustc_bin": toolchain["rustc_bin"],
            "verified_files": len(toolchain["files"]),
            "verified_symlinks": len(toolchain["symlinks"]),
        }
    except Exception as exc:
        diagnostics["errors"].append(str(exc))
        return fail_zero("toolchain_intact")

    try:
        agent_uid = phase_isolator.resolve_agent_uid(AGENT_USER)
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
        for uid in (BASELINE_UID, CANDIDATE_UID):
            if uid != agent_uid:
                phase_isolator.isolate_phase(uid, check_gpu=False)
        hard_gates["agent_isolated"] = True
    except Exception as exc:
        diagnostics["errors"].append(f"agent_isolated: {exc}")
        return fail_zero("agent_isolated")

    try:
        _verify_cargo_manifests_intact(args.workspace_root, args.workspace_rust, args.manifest_sha)
        hard_gates["cargo_manifests_intact"] = True
    except Exception as exc:
        diagnostics["errors"].append(str(exc))
        return fail_zero("cargo_manifests_intact")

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
                return fail_zero("snapshot_clean")
            hard_gates["snapshot_clean"] = True

            staged_cand_rust = work_root / "staged_cand_rust"
            shutil.copytree(args.baseline_rust, staged_cand_rust, symlinks=False)
            shutil.rmtree(staged_cand_rust / "src" / "tokenizer" / "src")
            shutil.copytree(cand_tok_src_snap, staged_cand_rust / "src" / "tokenizer" / "src", symlinks=False)

            driver_bin_dir = work_root / "driver_bins"
            driver_bin_dir.mkdir(mode=0o755, exist_ok=False)
            try:
                base_bin, base_vv = _compile_driver(
                    label="baseline",
                    rust_src_tree=args.baseline_rust,
                    prewarmed_target=args.prewarmed_target,
                    cargo_vendor_cfg=args.cargo_vendor_cfg,
                    toolchain=toolchain,
                    work_root=work_root,
                    bin_out_dir=driver_bin_dir,
                    uid=BASELINE_UID,
                    gid=BASELINE_GID,
                    jobs=jobs,
                )
                diagnostics["compiler_versions"]["baseline_driver"] = base_vv
                cand_bin, cand_vv = _compile_driver(
                    label="candidate",
                    rust_src_tree=staged_cand_rust,
                    prewarmed_target=args.prewarmed_target,
                    cargo_vendor_cfg=args.cargo_vendor_cfg,
                    toolchain=toolchain,
                    work_root=work_root,
                    bin_out_dir=driver_bin_dir,
                    uid=CANDIDATE_UID,
                    gid=CANDIDATE_GID,
                    jobs=jobs,
                )
                diagnostics["compiler_versions"]["candidate_driver"] = cand_vv
                os.chmod(driver_bin_dir, 0o555)
                hard_gates["driver_builds_succeeded"] = base_bin.is_file() and cand_bin.is_file()
            except Exception as exc:
                diagnostics["errors"].append(str(exc))
                return fail_zero("driver_builds_succeeded")

            # Phase 1: Exhaustive parent-graded correctness battery runs BEFORE
            # candidate-editable unit tests so defects are always caught by the parent oracle.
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
                    return fail_zero("correctness_parity")
                hard_gates["correctness_parity"] = True
            except Exception as exc:
                diagnostics["errors"].append(f"correctness_battery: {exc}")
                return fail_zero("correctness_parity")

            # Run existing library unit tests AFTER trusted parent correctness passes.
            try:
                ut_vv = _run_candidate_unit_tests(
                    staged_cand_rust,
                    args.prewarmed_target,
                    args.cargo_vendor_cfg,
                    toolchain,
                    work_root,
                    jobs,
                )
                diagnostics["compiler_versions"]["candidate_unit_tests"] = ut_vv
                hard_gates["candidate_unit_tests"] = True
            except Exception as exc:
                diagnostics["errors"].append(str(exc))
                return fail_zero("candidate_unit_tests")

            # Phase 2: Alternating base/cand/noop timed benchmark inside 5% dual-sided drift gate.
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
                    probe_fn=lambda: profiler.default_cpu_baseline_probe(DRIFT_PROBE_ITERATIONS),
                    max_drift=MAX_DRIFT,
                    max_retries=2,
                    on_before_attempt=_before_attempt,
                )
                hard_gates["drift_stable"] = True
                diagnostics["drift"] = {
                    "pre_sec": drift_report.pre_sec,
                    "post_sec": drift_report.post_sec,
                    "drift_ratio": drift_report.drift_ratio,
                    "max_drift": MAX_DRIFT,
                    "attempts": drift_report.attempts,
                }
            except Exception as exc:
                diagnostics["errors"].append(f"benchmark_or_drift_gate: {exc}")
                return fail_zero("drift_stable")

            if bench["digest_mismatch_reasons"]:
                diagnostics["errors"].extend(bench["digest_mismatch_reasons"][:10])
                return fail_zero("timed_digest_parity")
            hard_gates["timed_digest_parity"] = True

            base_hwm = int(bench["base_max_vmhwm_bytes"])
            cand_hwm = int(bench["cand_max_vmhwm_bytes"])
            vmhwm_limit = min(
                MAX_CANDIDATE_VMHWM_BYTES,
                max(int(base_hwm * MAX_VMHWM_MULT_VS_BASE), base_hwm + VMHWM_HEADROOM_BYTES),
            )
            diagnostics["vmhwm"] = {
                "base_max_vmhwm_bytes": base_hwm,
                "cand_max_vmhwm_bytes": cand_hwm,
                "vmhwm_limit_bytes": vmhwm_limit,
            }
            if base_hwm <= 0 or cand_hwm <= 0 or cand_hwm > vmhwm_limit:
                diagnostics["errors"].append(
                    f"memory_rss_bounded failed: base_vmhwm={base_hwm} cand_vmhwm={cand_hwm} "
                    f"limit={vmhwm_limit}"
                )
                return fail_zero("memory_rss_bounded")
            hard_gates["memory_rss_bounded"] = True
        finally:
            ipc_harness._chmod_dirs_nofollow(work_root, 0o700)

    phase_isolator.isolate_phase(BASELINE_UID, check_gpu=False)
    phase_isolator.isolate_phase(CANDIDATE_UID, check_gpu=False)

    if not all(hard_gates.values()):
        first_failed = next((k for k, v in hard_gates.items() if not v), "unknown")
        return fail_zero(first_failed)

    try:
        scores = score_benchmark_metrics(bench)
    except Exception as exc:
        diagnostics["errors"].append(f"scoring_failed: {exc}")
        return fail_zero("scoring")

    diagnostics["timing"] = scores["per_backend"]
    diagnostics["workload"] = {
        "warmup_rounds": WARMUP_ROUNDS,
        "timed_rounds": TIMED_ROUNDS,
        "batches_per_backend": BATCHES_PER_BACKEND,
        "steps_per_batch": STEPS_PER_BATCH,
        "top_k_previews": TOP_K_PREVIEWS,
        "prompt_len": PROMPT_LEN,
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
