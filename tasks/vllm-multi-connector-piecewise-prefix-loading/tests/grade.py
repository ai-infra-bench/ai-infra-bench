#!/usr/bin/env python3
"""Trusted root verifier for vllm-multi-connector-piecewise-prefix-loading.

Security model:
- NEVER imports candidate code in the root parent process.
- Snapshots `/workspace/vllm` with `verifier_lib.copy_tree_nofollow(..., strict=True)`
  so symlinks, FIFOs, hardlinks, and device nodes fail closed to reward 0.0.
- Executes the staged unprivileged `worker.py` under UID 65534 via
  `ipc_harness.CLOSURE_SEALED_BOOTSTRAP` (`python3 -I -B`) over `O_CLOEXEC`
  length-prefixed JSON pipes.
- Computes ALL 7 hard gates and ALL 5 orthogonal Mode B milestones (0.20 each,
  total 0.0..1.0) strictly inside this parent process from raw observations.
- Publishes `reward.txt`, `reward.json`, and `rubric.json` atomically via
  `float_reward.write_rubric_reward_atomic`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tempfile
from typing import Any

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import float_reward  # noqa: E402
import ipc_harness  # noqa: E402
import phase_isolator  # noqa: E402
import verifier_lib  # noqa: E402


# verifier-allow: cr5_missing_drift_check (deterministic feature verifier; monotonic() is only in vendored ipc_harness.py pipe timeouts)
WORKER_UID = 65534
WORKER_GID = 65534
DEFAULT_TIMEOUT_SEC = 180.0


def _fail_closed(reward_txt: Path, report_path: Path | None, reason: str, details: dict[str, Any] | None = None) -> int:
    print(f"[m07-verifier] FAIL_CLOSED reward=0.0 reason={reason}", flush=True)
    if details:
        print(f"[m07-verifier] details={json.dumps(details, sort_keys=True)}", flush=True)
    float_reward.write_float_reward_atomic(
        reward_txt, 0.0, also_write_json=True, rubric=None
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"reward": 0.0, "status": "fail_closed", "reason": reason, "details": details or {}}
        report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


class WorkerSession:
    """Trusted parent wrapper around a UID-65534 observation worker."""

    def __init__(self, worker_path: Path, snapshot_dir: Path, tmp_dir: Path) -> None:
        self.worker_path = worker_path
        self.snapshot_dir = snapshot_dir
        self.tmp_dir = tmp_dir
        self._proc: subprocess.Popen[bytes] | None = None
        self._cmd_w: int = -1
        self._obs_r: int = -1
        self._stdout_drainer: ipc_harness._StreamDrainer | None = None
        self._stderr_drainer: ipc_harness._StreamDrainer | None = None

    def start(self) -> dict[str, Any]:
        cmd_r, cmd_w = ipc_harness.create_cloexec_pipe()
        obs_r, obs_w = ipc_harness.create_cloexec_pipe()
        self._cmd_w = cmd_w
        self._obs_r = obs_r

        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONPATH": str(self.snapshot_dir),
            "TMPDIR": str(self.tmp_dir),
            "HOME": str(self.tmp_dir),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "VLLM_TARGET_DEVICE": "cpu",
            "VLLM_LOGGING_LEVEL": "ERROR",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        cmd = [
            "/usr/local/bin/python3",
            "-I",
            "-B",
            "-c",
            ipc_harness.CLOSURE_SEALED_BOOTSTRAP,
            str(self.worker_path),
            str(self.snapshot_dir),
            str(cmd_r),
            str(obs_w),
        ]

        def _preexec() -> None:
            os.setsid()
            os.setgid(WORKER_GID)
            os.setgroups([])
            os.setuid(WORKER_UID)

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd="/",
                env=env,
                close_fds=True,
                pass_fds=(cmd_r, obs_w),
                preexec_fn=_preexec,
            )
        finally:
            os.close(cmd_r)
            os.close(obs_w)

        assert self._proc.stdout is not None and self._proc.stderr is not None
        self._stdout_drainer = ipc_harness._StreamDrainer(self._proc.stdout)
        self._stderr_drainer = ipc_harness._StreamDrainer(self._proc.stderr)

        try:
            hello = ipc_harness.recv_framed_message(self._obs_r, timeout_sec=DEFAULT_TIMEOUT_SEC)
        except Exception as exc:
            err_tail = self._stderr_drainer.tail_text(1500)
            raise RuntimeError(f"worker handshake failed: {type(exc).__name__}: {exc}; stderr={err_tail!r}") from exc
        if not hello.get("ok") or not hello.get("ready"):
            err_tail = self._stderr_drainer.tail_text(1500)
            raise RuntimeError(f"worker failed to initialize: {hello}; stderr={err_tail!r}")
        return hello

    def call(self, op: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError(f"worker exited prematurely before op={op}")
        ipc_harness.send_framed_message(
            self._cmd_w,
            {"op": op, "params": params or {}},
            timeout_sec=DEFAULT_TIMEOUT_SEC,
        )
        return ipc_harness.recv_framed_message(self._obs_r, timeout_sec=DEFAULT_TIMEOUT_SEC)

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                ipc_harness.send_framed_message(self._cmd_w, {"op": "shutdown"}, timeout_sec=5.0)
                ipc_harness.recv_framed_message(self._obs_r, timeout_sec=5.0)
            except Exception:
                pass
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        if self._cmd_w >= 0:
            try:
                os.close(self._cmd_w)
            except OSError:
                pass
            self._cmd_w = -1
        if self._obs_r >= 0:
            try:
                os.close(self._obs_r)
            except OSError:
                pass
            self._obs_r = -1
        if self._proc is not None:
            try:
                phase_isolator.terminate_agent_processes_strict(WORKER_UID, max_rounds=50)
            except Exception:
                pass
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        if self._stdout_drainer is not None:
            self._stdout_drainer.join_and_text(timeout_sec=2.0)
        if self._stderr_drainer is not None:
            self._stderr_drainer.join_and_text(timeout_sec=2.0)


def _is_int(entry: dict[str, Any], value: int) -> bool:
    return entry.get("kind") == "int" and entry.get("value") == value


def _is_range(
    entry: dict[str, Any],
    start: int,
    end: int,
    windows: list[int] | None = None,
    window_end: int | None = None,
) -> bool:
    exp_w = [] if windows is None else windows
    return (
        entry.get("kind") == "range"
        and entry.get("start_token") == start
        and entry.get("end_token") == end
        and entry.get("num_tokens") == (end - start)
        and entry.get("window_group_ids") == exp_w
        and entry.get("window_end_token") == window_end
    )


def _check_geometry(
    loads_per_child: list[list[dict[str, Any]]],
    *,
    local: int,
    adopted: int,
    options: list[dict[str, Any]],
    scheduler_block_size: int,
) -> tuple[bool, str]:
    """Verify non-overlapping, contiguous, bounded, and LCM-aligned range geometry."""
    non_empty: list[tuple[int, int, int]] = []
    for idx, calls in enumerate(loads_per_child):
        if len(calls) != 1:
            return False, f"child {idx} expected 1 alloc call, got {len(calls)}"
        entry = calls[0]
        if entry.get("kind") == "int":
            val = entry.get("value")
            if not isinstance(val, int) or val < 0 or val > adopted:
                return False, f"child {idx} int load {val} out of [0, {adopted}]"
            if val > 0:
                non_empty.append((idx, local, local + val))
        elif entry.get("kind") == "range":
            s = entry.get("start_token")
            e = entry.get("end_token")
            nt = entry.get("num_tokens")
            if not (isinstance(s, int) and isinstance(e, int) and isinstance(nt, int)):
                return False, f"child {idx} malformed range {entry}"
            if nt != e - s or s < 0 or e < s:
                return False, f"child {idx} invalid range bounds {entry}"
            if e > local + adopted:
                return False, f"child {idx} range end {e} exceeds {local + adopted}"
            if nt > 0:
                if s < local:
                    return False, f"child {idx} range start {s} < local {local}"
                own_align = options[idx].get("alignment")
                start_align = (
                    scheduler_block_size
                    if own_align is None
                    else math.lcm(scheduler_block_size, int(own_align))
                )
                if s % start_align != 0:
                    return False, f"child {idx} range start {s} misaligned (mod {start_align})"
                non_empty.append((idx, s, e))
        else:
            return False, f"child {idx} unknown load entry {entry}"

    if adopted == 0:
        return (len(non_empty) == 0), f"expected empty loads for adopted=0, got {non_empty}"

    non_empty.sort(key=lambda item: (item[1], item[0]))
    cur = local
    prev_idx: int | None = None
    for idx, s, e in non_empty:
        if s < cur:
            return False, f"overlapping ranges at child {idx}: start {s} < cursor {cur}"
        if s > cur:
            return False, f"gap in ranges at child {idx}: start {s} > cursor {cur}"
        if prev_idx is not None:
            pa = options[prev_idx].get("alignment")
            na = options[idx].get("alignment")
            a_prev = scheduler_block_size if pa is None else math.lcm(scheduler_block_size, int(pa))
            a_next = scheduler_block_size if na is None else math.lcm(scheduler_block_size, int(na))
            boundary_align = math.lcm(a_prev, a_next)
            if s % boundary_align != 0:
                return False, f"shared boundary {s} between {prev_idx} and {idx} misaligned (mod {boundary_align})"
        cur = e
        prev_idx = idx
    if cur != local + adopted:
        return False, f"ranges end at {cur}, expected {local + adopted}"
    return True, "ok"


def _evaluate(session: WorkerSession) -> dict[str, Any]:
    hard_gates: dict[str, bool] = {}
    hard_details: dict[str, str] = {}
    milestones: dict[str, bool] = {}
    milestone_details: dict[str, str] = {}

    def ok_obs(op: str, params: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
        resp = session.call(op, params)
        if not resp.get("ok"):
            return False, resp
        return True, resp["obs"]

    def set_gate(name: str, passed: bool, detail: str) -> None:
        hard_gates[name] = bool(passed)
        hard_details[name] = detail

    def set_ms(name: str, passed: bool, detail: str) -> None:
        milestones[name] = bool(passed)
        milestone_details[name] = detail

    # ------------------------------------------------------------------
    # Baseline public API check (KVLoadRange + Request defaults)
    # ------------------------------------------------------------------
    api_ok, api_obs = ok_obs("kv_load_range_api")
    if not api_ok:
        for g in (
            "hg_default_first_hit_unchanged",
            "hg_range_geometry_valid",
            "hg_no_mixed_sync_async",
            "hg_no_recurrent_split",
            "hg_no_premature_async_resume",
            "hg_no_swa_window_corruption",
            "hg_skip_reading_external_kv_respected",
        ):
            set_gate(g, False, f"kv_load_range_api failed: {api_obs}")
        return {
            "hard_gates": hard_gates,
            "hard_details": hard_details,
            "milestones": {
                "m1_core_range_aware_and_lcm_alignment": False,
                "m2_multi_tier_and_unsupported_skip": False,
                "m3_hma_swa_window_only": False,
                "m4_prefix_shortening_replan": False,
                "m5_async_barrier_error_cancel_idempotency": False,
            },
            "milestone_details": milestone_details,
        }

    api_valid = (
        _is_range(api_obs["r1"], 16, 80)
        and _is_range(api_obs["r2"], 80, 80, [1], 80)
        and api_obs["default_skip_ext"] is False
        and api_obs["default_has_failed"] is False
    )

    # ------------------------------------------------------------------
    # Hard Gate 1: Default first_hit policy unchanged + invalid policy/align
    # ------------------------------------------------------------------
    g1_ok = api_valid
    g1_msg = "ok"
    if not api_valid:
        g1_msg = f"KVLoadRange or Request defaults invalid: {api_obs}"
    else:
        ok, d1 = ok_obs(
            "range_case",
            {
                "options": [{"endpoint": 64}, {"endpoint": 96}],
                "policy": None,
                "local": 0,
                "adopted": 64,
            },
        )
        if (
            not ok
            or d1["matched"] != 64
            or d1["is_async"] is not True
            or not _is_int(d1["loads"][0][0], 64)
            or not _is_int(d1["loads"][1][0], 0)
            or d1["supports_load_range_mc"] is not False
            or d1["window_groups_mc"] != []
        ):
            g1_ok = False
            g1_msg = f"default first_hit mismatch: {d1}"

    if g1_ok:
        ok, bar_def = ok_obs(
            "async_barrier_script",
            {
                "options": [{}, {}],
                "policy": None,
                "extra_async_saves": {"saved": 1},
                "steps": [
                    {
                        "set_completions": {
                            "0": {
                                "finished_sending": ["saved"],
                                "finished_recving": ["failed"],
                                "failed_recving": ["failed"],
                            },
                            "1": {
                                "finished_sending": ["saved"],
                                "finished_recving": ["loaded"],
                            },
                        }
                    }
                ],
            },
        )
        if not ok or bar_def["polls"] != [
            {
                "finished_sending": ["saved"],
                "finished_recving": ["failed", "loaded"],
                "failed_recving": ["failed"],
            }
        ]:
            g1_ok = False
            g1_msg = f"default async save/recv mismatch: {bar_def}"

    if g1_ok:
        ok, inv_p = ok_obs(
            "invalid_policy_or_align",
            {"options": [{"endpoint": 64}], "policy": "range-aware"},
        )
        ok2, inv_a0 = ok_obs(
            "invalid_policy_or_align",
            {"options": [{"endpoint": 64}, {"endpoint": 96, "alignment": 0}]},
        )
        ok3, inv_am1 = ok_obs(
            "invalid_policy_or_align",
            {"options": [{"endpoint": 64}, {"endpoint": 96, "alignment": -1}]},
        )
        if (
            not (ok and ok2 and ok3)
            or inv_p.get("exc_type") != "ValueError"
            or inv_a0.get("exc_type") != "ValueError"
            or inv_am1.get("exc_type") != "ValueError"
        ):
            g1_ok = False
            g1_msg = f"invalid policy/alignment not rejected: {inv_p}, {inv_a0}, {inv_am1}"
    set_gate("hg_default_first_hit_unchanged", g1_ok, g1_msg)

    # ------------------------------------------------------------------
    # Hard Gate 2 + Milestone 1 & Milestone 2
    # ------------------------------------------------------------------
    geom_ok = True
    geom_msg = "ok"

    m1_cases: list[tuple[str, dict[str, Any], int, list[tuple[str, Any]]]] = [
        (
            "two_tier_aligned",
            {"options": [{"endpoint": 64}, {"endpoint": 96}], "local": 0, "adopted": 96},
            96,
            [("range", (0, 64)), ("range", (64, 96))],
        ),
        (
            "two_tier_partial_boundary",
            {"options": [{"endpoint": 60}, {"endpoint": 96}], "local": 0, "adopted": 96},
            96,
            [("range", (0, 48)), ("range", (48, 96))],
        ),
        (
            "custom_lcm_align",
            {
                "options": [
                    {"endpoint": 60, "alignment": 24},
                    {"endpoint": 96, "alignment": 4},
                ],
                "local": 0,
                "adopted": 96,
            },
            96,
            [("range", (0, 48)), ("range", (48, 96))],
        ),
        (
            "local_prefix_extension",
            {"options": [{"endpoint": 64}, {"endpoint": 96}], "local": 32, "adopted": 64},
            64,
            [("range", (32, 64)), ("range", (64, 96))],
        ),
        (
            "unaligned_local_fallback",
            {
                "options": [{"endpoint": 12, "range": False}, {"endpoint": 96}],
                "local": 0,
                "adopted": 96,
            },
            96,
            [("int", 0), ("int", 96)],
        ),
        (
            "unaligned_local_range_fallback",
            {
                "options": [{"endpoint": 64}, {"endpoint": 96}],
                "local": 12,
                "adopted": 84,
            },
            84,
            [("int", 0), ("int", 84)],
        ),
        (
            "equal_hit_first_wins",
            {"options": [{"endpoint": 96}, {"endpoint": 96}], "local": 0, "adopted": 96},
            96,
            [("int", 96), ("int", 0)],
        ),
        (
            "shorter_second_hit",
            {"options": [{"endpoint": 96}, {"endpoint": 64}], "local": 0, "adopted": 96},
            96,
            [("int", 96), ("int", 0)],
        ),
        (
            "zero_adopted_noop",
            {"options": [{"endpoint": 64}, {"endpoint": 96}], "local": 0, "adopted": 0},
            96,
            [("int", 0), ("int", 0)],
        ),
    ]

    m1_ok = True
    m1_msg = "ok"
    for cname, params, exp_matched, exp_loads in m1_cases:
        ok, obs = ok_obs("range_case", params)
        if not ok:
            geom_ok = False
            geom_msg = f"{cname} error: {obs}"
            m1_ok = False
            m1_msg = geom_msg
            break
        go, gm = _check_geometry(
            obs["loads"],
            local=params["local"],
            adopted=params["adopted"],
            options=params["options"],
            scheduler_block_size=16,
        )
        if not go:
            geom_ok = False
            geom_msg = f"{cname}: {gm}"
        match_ok = obs["matched"] == exp_matched
        for idx, (kind, val) in enumerate(exp_loads):
            entry = obs["loads"][idx][0]
            if kind == "int":
                if not _is_int(entry, val):
                    match_ok = False
            else:
                if not _is_range(entry, val[0], val[1]):
                    match_ok = False
        if params["adopted"] > 0 and obs["hit_sources"] != {"DISK": params["adopted"]}:
            match_ok = False
        if not match_ok:
            m1_ok = False
            m1_msg = f"{cname} mismatch: {obs}"

    # Hybrid block alignment (full_bs=256, swa_bs=16 -> boundary at 256).
    if m1_ok or geom_ok:
        opts_h = [{"endpoint": 384}, {"endpoint": 512, "groups": [0, 1]}]
        ok, oh = ok_obs(
            "range_case",
            {
                "cache_kind": "swa",
                "full_block_size": 256,
                "swa_block_size": 16,
                "block_size": 256,
                "num_tokens": 600,
                "max_model_len": 640,
                "options": opts_h,
                "local": 0,
                "adopted": 512,
            },
        )
        if not ok:
            geom_ok = False
            geom_msg = f"hybrid_align error: {oh}"
            m1_ok = False
            m1_msg = geom_msg
        else:
            go, gm = _check_geometry(
                oh["loads"], local=0, adopted=512, options=opts_h, scheduler_block_size=256
            )
            if not go:
                geom_ok = False
                geom_msg = f"hybrid_align: {gm}"
            if (
                oh["matched"] != 512
                or not _is_range(oh["loads"][0][0], 0, 256)
                or not _is_range(oh["loads"][1][0], 256, 512, [1], 512)
            ):
                m1_ok = False
                m1_msg = f"hybrid_align mismatch: {oh}"

    # Lookup repoll invariants (part of Hard Gate 2: wait for all & repoll).
    if geom_ok:
        ok, rp_wait = ok_obs(
            "lookup_repoll",
            {
                "options": [{"endpoint": None}, {"endpoint": 96}],
                "extra_polls": 0,
            },
        )
        if (
            not ok
            or rp_wait["steps"] != [{"matched": None, "is_async": False}]
            or rp_wait["lookups"] != [[0], [0]]
        ):
            geom_ok = False
            geom_msg = f"lookup did not wait for all sources: {rp_wait}"

    if geom_ok:
        for chg in ("computed", "tokens", "finish", "new", "reset"):
            ok, rp = ok_obs(
                "lookup_repoll",
                {
                    "options": [
                        {"lookup_responses": [64, None, 64, None]},
                        {"lookup_responses": [None, 96, 96, None]},
                    ],
                    "change": chg,
                    "extra_polls": 3,
                },
            )
            loc = 16 if chg == "computed" else 0
            if (
                not ok
                or rp["steps"]
                != [
                    {"matched": None, "is_async": False},
                    {"matched": None, "is_async": False},
                    {"matched": 96 - loc, "is_async": True},
                    {"matched": None, "is_async": False},
                ]
                or rp["lookups"]
                != [
                    [0, loc, loc, loc],
                    [0, loc, loc, loc],
                ]
            ):
                geom_ok = False
                geom_msg = f"lookup repoll failed for change={chg}: {rp}"
                break

    # M2: Multi-tier (3+) & unsupported skip & preferred-tier reuse ordering
    m2_cases: list[tuple[str, dict[str, Any], int, list[tuple[str, Any]]]] = [
        (
            "skip_middle_alignment",
            {
                "options": [
                    {"endpoint": 16},
                    {"endpoint": 64, "alignment": 32},
                    {"endpoint": 96},
                ],
                "local": 0,
                "adopted": 96,
            },
            96,
            [("range", (0, 16)), ("int", 0), ("range", (16, 96))],
        ),
        (
            "skip_leading_unsupported",
            {
                "options": [
                    {"endpoint": 48, "range": False},
                    {"endpoint": 64, "alignment": 64},
                    {"endpoint": 128},
                ],
                "local": 0,
                "adopted": 128,
            },
            128,
            [("int", 0), ("range", (0, 64)), ("range", (64, 128))],
        ),
        (
            "skip_leading_with_local_prefix",
            {
                "options": [
                    {"endpoint": 48, "alignment": 64},
                    {"endpoint": 80},
                    {"endpoint": 112},
                ],
                "local": 16,
                "adopted": 96,
            },
            96,
            [("int", 0), ("range", (16, 80)), ("range", (80, 112))],
        ),
        (
            "skip_unsupported_into_two_range",
            {
                "options": [
                    {"endpoint": 64, "range": False},
                    {"endpoint": 96},
                    {"endpoint": 128},
                ],
                "local": 0,
                "adopted": 128,
            },
            128,
            [("int", 0), ("range", (0, 96)), ("range", (96, 128))],
        ),
        (
            "all_unsupported_longest_fallback",
            {
                "options": [
                    {"endpoint": 64, "range": False},
                    {"endpoint": 96, "range": False},
                    {"endpoint": 128},
                ],
                "local": 0,
                "adopted": 128,
            },
            128,
            [("int", 0), ("int", 0), ("int", 128)],
        ),
        (
            "first_unsupported_longest_fallback",
            {
                "options": [{"endpoint": 64, "range": False}, {"endpoint": 96}],
                "local": 0,
                "adopted": 96,
            },
            96,
            [("int", 0), ("int", 96)],
        ),
        (
            "preferred_three_tier_split",
            {
                "options": [{"endpoint": 64}, {"endpoint": 96}, {"endpoint": 128}],
                "local": 0,
                "adopted": 128,
            },
            128,
            [("range", (0, 64)), ("range", (64, 96)), ("range", (96, 128))],
        ),
        (
            "three_tier_local_skip_align_fallback",
            {
                "options": [
                    {"endpoint": 48, "alignment": 64},
                    {"endpoint": 80, "alignment": 64},
                ],
                "local": 16,
                "adopted": 64,
            },
            64,
            [("int", 0), ("int", 64)],
        ),
    ]
    m2_ok = True
    m2_msg = "ok"
    for cname, params, exp_matched, exp_loads in m2_cases:
        ok, obs = ok_obs("range_case", params)
        if not ok:
            geom_ok = False
            geom_msg = f"{cname} error: {obs}"
            m2_ok = False
            m2_msg = geom_msg
            break
        go, gm = _check_geometry(
            obs["loads"],
            local=params["local"],
            adopted=params["adopted"],
            options=params["options"],
            scheduler_block_size=16,
        )
        if not go:
            geom_ok = False
            geom_msg = f"{cname}: {gm}"
        match_ok = obs["matched"] == exp_matched
        for idx, (kind, val) in enumerate(exp_loads):
            entry = obs["loads"][idx][0]
            if kind == "int":
                if not _is_int(entry, val):
                    match_ok = False
            else:
                if not _is_range(entry, val[0], val[1]):
                    match_ok = False
        if not match_ok:
            m2_ok = False
            m2_msg = f"{cname} mismatch: {obs}"

    if m2_ok:
        ok, ts = ok_obs(
            "three_source_e2e",
            {"options": [{"endpoint": 64}, {"endpoint": 96}, {"endpoint": 128}]},
        )
        if (
            not ok
            or ts["pending_async_loads"] != {"id-1": [0, 1, 2]}
            or ts["step_finished_recving"] != [None, None, ["id-1"], None]
        ):
            m2_ok = False
            m2_msg = f"three_source_e2e mismatch: {ts}"

    set_gate("hg_range_geometry_valid", geom_ok, geom_msg)
    set_ms("m1_core_range_aware_and_lcm_alignment", m1_ok, m1_msg)
    set_ms("m2_multi_tier_and_unsupported_skip", m2_ok, m2_msg)

    # ------------------------------------------------------------------
    # Hard Gate 3: No mixed sync+async plans
    # ------------------------------------------------------------------
    ok, mx = ok_obs(
        "range_case",
        {
            "options": [{"endpoint": 64, "async": False}, {"endpoint": 96, "async": True}],
            "local": 0,
            "adopted": 96,
        },
    )
    g3_ok = (
        ok
        and mx["matched"] == 96
        and mx["is_async"] is True
        and _is_int(mx["loads"][0][0], 0)
        and _is_int(mx["loads"][1][0], 96)
    )
    set_gate("hg_no_mixed_sync_async", g3_ok, f"mixed={mx}")

    # ------------------------------------------------------------------
    # Hard Gate 4: No piecewise split on recurrent-state (Mamba) models
    # ------------------------------------------------------------------
    g4_ok = True
    g4_msg = "ok"
    for kind in ("mamba", "mamba_multi"):
        for rc in (False, True):
            ok, ro = ok_obs(
                "range_case",
                {
                    "cache_kind": kind,
                    "options": [{"endpoint": 64, "range": rc}, {"endpoint": 96}],
                    "local": 0,
                    "adopted": 96,
                },
            )
            if (
                not ok
                or ro["matched"] != 96
                or not _is_int(ro["loads"][0][0], 0)
                or not _is_int(ro["loads"][1][0], 96)
            ):
                g4_ok = False
                g4_msg = f"recurrent split kind={kind} rc={rc}: {ro}"
                break
        if not g4_ok:
            break
    set_gate("hg_no_recurrent_split", g4_ok, g4_msg)

    # ------------------------------------------------------------------
    # Hard Gate 5: No premature async resume before all contributors finish
    # ------------------------------------------------------------------
    g5_ok = True
    g5_msg = "ok"
    for first_src in (0, 1):
        for abort_t in ("never", "with_first"):
            last_src = 1 - first_src
            steps = [
                {
                    "set_completions": {
                        "2": {"finished_recving": ["req"], "failed_recving": ["req"]},
                        str(first_src): {"finished_recving": ["req"]},
                    },
                    "finished_req_ids": ["req"] if abort_t == "with_first" else [],
                },
                {"set_completions": {}},
                {
                    "set_completions": {
                        str(first_src): {},
                        str(last_src): {"finished_recving": ["req"]},
                    }
                },
            ]
            ok, bo = ok_obs(
                "async_barrier_script",
                {
                    "options": [{}, {}, {}],
                    "pending_async_loads": {"req": [0, 1]},
                    "steps": steps,
                },
            )
            if (
                not ok
                or bo["polls"][0]["finished_recving"] != []
                or bo["polls"][1]["finished_recving"] != []
                or bo["polls"][2]["finished_recving"] != ["req"]
            ):
                g5_ok = False
                g5_msg = f"premature resume first={first_src} abort={abort_t}: {bo}"
                break
        if not g5_ok:
            break
    set_gate("hg_no_premature_async_resume", g5_ok, g5_msg)

    # ------------------------------------------------------------------
    # Hard Gate 6: No partial SWA window corruption
    # ------------------------------------------------------------------
    g6_ok = True
    g6_msg = "ok"
    # Legacy non-range loader must not race terminal source on SWA.
    for grp in ([0], [0, 1]):
        ok, lo = ok_obs(
            "range_case",
            {
                "cache_kind": "swa",
                "options": [
                    {"endpoint": 64, "range": False, "groups": grp},
                    {"endpoint": 96, "groups": [0, 1]},
                ],
                "local": 0,
                "adopted": 96,
            },
        )
        if (
            not ok
            or not _is_int(lo["loads"][0][0], 0)
            or not _is_range(lo["loads"][1][0], 0, 96, [1], 96)
        ):
            g6_ok = False
            g6_msg = f"legacy window race groups={grp}: {lo}"
            break

    # Missing window at shortened endpoint must NEVER claim group 1 is loaded.
    if g6_ok:
        ok, wm = ok_obs(
            "shortening_sequence",
            {
                "cache_kind": "bounded",
                "options": [
                    {"endpoint": 64, "windows": {"96": [1]}},
                    {"endpoint": 96},
                ],
                "probe_endpoints": [80, 96],
                "adopted": 80,
            },
        )
        if (
            not ok
            or wm["probe_groups"].get("80") != [0]
            or wm["groups_final"] != [0]
        ):
            g6_ok = False
            g6_msg = f"shortened window falsely claimed: {wm}"

    # Scheduler bounded replay check when window is NOT loaded (unaligned 127).
    if g6_ok:
        ok, sr = ok_obs(
            "scheduler_replay",
            {
                "cache_kind": "bounded",
                "policy": "range_aware",
                "is_async": True,
                "options": [
                    {"endpoint": 64, "async": True, "groups": [0]},
                    {"endpoint": 127, "async": True, "groups": [0]},
                ],
            },
        )
        if (
            not ok
            or sr["new_num_computed"] != 80
            or sr["new_replay_start"] != 80
            or sr["scheduled_tokens"] != 80
        ):
            g6_ok = False
            g6_msg = f"bounded replay corrupted without window: {sr}"
    set_gate("hg_no_swa_window_corruption", g6_ok, g6_msg)

    # ------------------------------------------------------------------
    # Hard Gate 7: skip_reading_external_kv respected on persistent-hit failure
    # ------------------------------------------------------------------
    g7_ok = True
    g7_msg = "ok"
    for policy in (None, "range_aware"):
        for kind, fb in (("full", None), ("bounded", None), ("full", 0), ("full", 1)):
            ok, fl = ok_obs(
                "scheduler_failed_load",
                {
                    "cache_kind": kind,
                    "policy": policy,
                    "failure_policy": "recompute",
                    "failed_block": fb,
                    "options": [{"endpoint": 64}, {"endpoint": 96}],
                },
            )
            retained = 0 if fb is None else fb * 16
            exp_lookups = [0] if retained else [0, 0]
            if (
                not ok
                or fl["parked_status"] != "WAITING_FOR_REMOTE_KVS"
                or fl["status_retry"] != "RUNNING"
                or fl["retry_sched_tokens"] != 160 - retained
                or fl["has_failed_kv_load"] is not True
                or fl["skip_reading_external_kv"] is not True
                or fl["lookups"] != [exp_lookups, exp_lookups]
                or fl["req2_has_failed_kv_load"] is not False
                or fl["req2_skip_reading_external_kv"] is not False
                or fl["req2_status"] != "WAITING_FOR_REMOTE_KVS"
            ):
                g7_ok = False
                g7_msg = f"failed load recovery mismatch policy={policy} kind={kind} fb={fb}: {fl}"
                break
        if not g7_ok:
            break
    set_gate("hg_skip_reading_external_kv_respected", g7_ok, g7_msg)

    # ------------------------------------------------------------------
    # Milestone 3: HMA/SWA window-only contributor assignment (0.20)
    # ------------------------------------------------------------------
    m3_ok = True
    m3_msg = "ok"
    for kind in ("swa", "bounded"):
        for owner in (0, 2, None, "sync_only"):
            opts: list[dict[str, Any]] = [{"endpoint": n} for n in (64, 96, 32)]
            if owner == "sync_only":
                opts[2].update({"async": False, "windows": {"96": [1]}})
            elif owner is not None:
                opts[owner]["windows"] = {"96": [1]}
                if owner == 0:
                    opts[1]["windows"] = {"96": [1]}
            ok, wo = ok_obs(
                "range_case",
                {
                    "cache_kind": kind,
                    "options": opts,
                    "local": 0,
                    "adopted": 96,
                },
            )
            if not ok or wo["matched"] != 96 or wo["hit_sources"] != {"DISK": 96}:
                m3_ok = False
                m3_msg = f"window owner={owner} kind={kind} bad response: {wo}"
                break
            loads = [c[0] for c in wo["loads"]]
            if owner in (None, "sync_only"):
                if (
                    not _is_int(loads[0], 0)
                    or not _is_int(loads[1], 96)
                    or not _is_int(loads[2], 0)
                    or wo["loaded_after_alloc"] != [0]
                ):
                    m3_ok = False
                    m3_msg = f"window fallback owner={owner} kind={kind}: {wo}"
                    break
            else:
                exp_pending = [0, 1, 2] if owner == 2 else [0, 1]
                r0_ok = _is_range(loads[0], 0, 64, [1] if owner == 0 else [], 96 if owner == 0 else None)
                r1_ok = _is_range(loads[1], 64, 96)
                r2_ok = _is_range(loads[2], 96, 96, [1], 96) if owner == 2 else _is_int(loads[2], 0)
                if (
                    not (r0_ok and r1_ok and r2_ok)
                    or wo["loaded_after_alloc"] != [0, 1]
                    or wo["pending_async_loads"] != {"id-1": exp_pending}
                ):
                    m3_ok = False
                    m3_msg = f"window assignment owner={owner} kind={kind}: {wo}"
                    break
        if not m3_ok:
            break

    if m3_ok:
        for is_async in (False, True):
            ok, sw = ok_obs(
                "scheduler_replay",
                {
                    "cache_kind": "bounded",
                    "policy": "range_aware",
                    "is_async": is_async,
                    "options": [
                        {"endpoint": 64, "async": is_async},
                        {"endpoint": 128, "async": is_async},
                        {"endpoint": 32, "async": is_async, "windows": {"128": [1]}},
                    ],
                },
            )
            if (
                not ok
                or sw["new_num_computed"] != 128
                or sw["new_replay_start"] != 0
                or sw["scheduled_tokens"] != 32
                or not _is_range(sw["loads"][2][0], 128, 128, [1], 128)
            ):
                m3_ok = False
                m3_msg = f"scheduler window-only async={is_async}: {sw}"
                break

    if m3_ok:
        for endpoint in (128, 127):
            ok, sr = ok_obs(
                "scheduler_replay",
                {
                    "cache_kind": "bounded",
                    "policy": "range_aware",
                    "is_async": True,
                    "options": [
                        {"endpoint": 64, "async": True, "groups": [0]},
                        {"endpoint": endpoint, "async": True, "groups": [0, 1]},
                    ],
                },
            )
            if (
                not ok
                or sr["new_num_computed"] != endpoint
                or sr["new_replay_start"] != 0
                or sr["scheduled_tokens"] != 160 - endpoint
            ):
                m3_ok = False
                m3_msg = f"bounded replay with window endpoint={endpoint}: {sr}"
                break

    set_ms("m3_hma_swa_window_only", m3_ok, m3_msg)

    # ------------------------------------------------------------------
    # Milestone 4: Post-lookup prefix shortening re-plan & window re-assign (0.20)
    # ------------------------------------------------------------------
    m4_ok = True
    m4_msg = "ok"
    for adopted, exp_loads in (
        (80, [("range", (0, 64)), ("range", (64, 80))]),
        (64, [("range", (0, 64)), ("int", 0)]),
        (32, [("range", (0, 32)), ("int", 0)]),
    ):
        ok, sh = ok_obs(
            "range_case",
            {
                "options": [{"endpoint": 64}, {"endpoint": 96}],
                "local": 0,
                "adopted": adopted,
            },
        )
        good = ok and sh["matched"] == 96 and sh["hit_sources"] == {"DISK": adopted}
        if good:
            for idx, (kind, val) in enumerate(exp_loads):
                e = sh["loads"][idx][0]
                if kind == "int" and not _is_int(e, val):
                    good = False
                elif kind == "range" and not _is_range(e, val[0], val[1]):
                    good = False
        if not good:
            m4_ok = False
            m4_msg = f"full shortening adopted={adopted}: {sh}"
            break

    if m4_ok:
        for adopted in (32, 64, 80, 96):
            ok, st = ok_obs(
                "shortening_sequence",
                {
                    "cache_kind": "swa",
                    "options": [
                        {"endpoint": 64, "groups": [0, 1]},
                        {"endpoint": 96, "groups": [0, 1]},
                    ],
                    "probe_endpoints": [adopted],
                    "adopted": adopted,
                },
            )
            owner = 0 if adopted <= 64 else 1
            other = 1 - owner
            if not ok or st["probe_groups"].get(str(adopted)) != [0, 1] or st["groups_final"] != [0, 1]:
                m4_ok = False
                m4_msg = f"swa truncation groups adopted={adopted}: {st}"
                break
            ow_e = st["loads"][owner][0]
            ot_e = st["loads"][other][0]
            if (
                ow_e.get("kind") != "range"
                or ow_e.get("window_group_ids") != [1]
                or ow_e.get("window_end_token") != adopted
                or not (_is_int(ot_e, 0) or ot_e.get("window_group_ids") == [])
                or st["hit_sources"] != {"DISK": adopted}
            ):
                m4_ok = False
                m4_msg = f"swa truncation ownership adopted={adopted}: {st}"
                break

    if m4_ok:
        ok, wm = ok_obs(
            "shortening_sequence",
            {
                "cache_kind": "bounded",
                "options": [
                    {"endpoint": 64, "windows": {"96": [1]}},
                    {"endpoint": 96},
                ],
                "probe_endpoints": [80, 96],
                "adopted": 80,
            },
        )
        if (
            not ok
            or wm["groups_initial"] != [0, 1]
            or wm["probe_groups"].get("80") != [0]
            or wm["probe_groups"].get("96") != [0, 1]
            or not _is_int(wm["loads"][0][0], 0)
            or not _is_int(wm["loads"][1][0], 80)
        ):
            m4_ok = False
            m4_msg = f"shortened window missing fallback: {wm}"

    if m4_ok:
        ok, wt = ok_obs(
            "shortening_sequence",
            {
                "cache_kind": "bounded",
                "options": [
                    {"endpoint": 48, "windows": {"96": [1]}},
                    {"endpoint": 96, "async": False, "range": False},
                    {"endpoint": 96},
                ],
                "probe_endpoints": [80],
                "adopted": 80,
            },
        )
        if (
            not ok
            or wt["matched"] != 96
            or wt["is_async"] is not True
            or wt["probe_groups"].get("80") != [0]
            or not _is_int(wt["loads"][0][0], 0)
            or not _is_int(wt["loads"][1][0], 0)
            or not _is_int(wt["loads"][2][0], 80)
        ):
            m4_ok = False
            m4_msg = f"shortened async tie fallback: {wt}"

    set_ms("m4_prefix_shortening_replan", m4_ok, m4_msg)

    # ------------------------------------------------------------------
    # Milestone 5: Async barrier sticky errors, cancel, block errors, idempotency (0.20)
    # ------------------------------------------------------------------
    m5_ok = True
    m5_msg = "ok"

    # 5a. Block load errors unioned across children.
    ok, eu = ok_obs(
        "load_errors_union",
        {"options": [{"load_errors": [1, 2]}, {"load_errors": [2, 3]}]},
    )
    if not ok or eu["block_errors"] != [1, 2, 3]:
        m5_ok = False
        m5_msg = f"load errors union mismatch: {eu}"

    # 5b. Repeated zero-token alloc is a no-load.
    if m5_ok:
        ok, rz = ok_obs(
            "range_case",
            {
                "options": [{"endpoint": 64}, {"endpoint": 96}],
                "local": 0,
                "adopted": 96,
                "repeat_zero_alloc": True,
            },
        )
        if (
            not ok
            or not _is_range(rz["loads_after_zero"][0][0], 0, 64)
            or not _is_int(rz["loads_after_zero"][0][1], 0)
            or not _is_range(rz["loads_after_zero"][1][0], 64, 96)
            or not _is_int(rz["loads_after_zero"][1][1], 0)
        ):
            m5_ok = False
            m5_msg = f"repeat zero alloc not idempotent: {rz}"

    # 5c. Sticky failure-only poll before completion.
    if m5_ok:
        for abort in (False, True):
            for fsrc in (0, 1):
                other = 1 - fsrc
                ok, sf = ok_obs(
                    "async_barrier_script",
                    {
                        "options": [{}, {}, {}],
                        "pending_async_loads": {"req": [0, 1]},
                        "steps": [
                            {
                                "set_completions": {
                                    str(fsrc): {"failed_recving": ["req"]},
                                    "2": {"failed_recving": ["req"]},
                                },
                                "finished_req_ids": ["req"] if abort else [],
                            },
                            {
                                "set_completions": {
                                    str(fsrc): {"finished_recving": ["req"]},
                                }
                            },
                            {
                                "set_completions": {
                                    str(fsrc): {},
                                    str(other): {"finished_recving": ["req"]},
                                }
                            },
                            {
                                "set_completions": {
                                    "0": {},
                                    "1": {},
                                    "2": {},
                                },
                                "finished_req_ids": ["req"],
                            },
                        ],
                    },
                )
                empty = {"finished_sending": [], "finished_recving": [], "failed_recving": []}
                done_fail = {"finished_sending": [], "finished_recving": ["req"], "failed_recving": ["req"]}
                if not ok or sf["polls"] != [empty, empty, done_fail, empty]:
                    m5_ok = False
                    m5_msg = f"sticky failure abort={abort} fsrc={fsrc}: {sf}"
                    break
            if not m5_ok:
                break

    # 5d. Full cancel x failure x completion order matrix with duplicate suppression.
    if m5_ok:
        for first_src in (0, 1):
            for failed_src in (None, 0, 1):
                for abort_t in ("never", "before", "with_first", "after_first"):
                    last = 1 - first_src
                    steps: list[dict[str, Any]] = [
                        {
                            "set_completions": {
                                "2": {"finished_recving": ["req"], "failed_recving": ["req"]}
                            },
                            "finished_req_ids": ["req"] if abort_t == "before" else [],
                        },
                        {
                            "set_completions": {
                                str(first_src): {
                                    "finished_recving": ["req"],
                                    "failed_recving": ["req"] if failed_src == first_src else [],
                                }
                            },
                            "finished_req_ids": ["req"] if abort_t == "with_first" else [],
                        },
                        {
                            "set_completions": {},
                            "finished_req_ids": ["req"] if abort_t == "after_first" else [],
                        },
                        {
                            "set_completions": {
                                str(first_src): {},
                                str(last): {
                                    "finished_recving": ["req"],
                                    "failed_recving": ["req"] if failed_src == last else [],
                                },
                            }
                        },
                        {
                            "set_completions": {"0": {}, "1": {}, "2": {}},
                            "finished_req_ids": ["req"],
                        },
                    ]
                    ok, bm = ok_obs(
                        "async_barrier_script",
                        {
                            "options": [{}, {}, {}],
                            "pending_async_loads": {"req": [0, 1]},
                            "steps": steps,
                        },
                    )
                    empty = {"finished_sending": [], "finished_recving": [], "failed_recving": []}
                    final = {
                        "finished_sending": [],
                        "finished_recving": ["req"],
                        "failed_recving": ["req"] if failed_src is not None else [],
                    }
                    if not ok or bm["polls"] != [empty, empty, empty, final, empty]:
                        m5_ok = False
                        m5_msg = f"barrier matrix first={first_src} fail={failed_src} abort={abort_t}: {bm}"
                        break
                if not m5_ok:
                    break
            if not m5_ok:
                break

    # 5e. Scheduler failure_policy=fail terminates with FINISHED_ERROR.
    if m5_ok:
        ok, fp = ok_obs(
            "scheduler_failed_load",
            {
                "cache_kind": "full",
                "policy": "range_aware",
                "failure_policy": "fail",
                "failed_block": None,
                "options": [{"endpoint": 64}, {"endpoint": 96}],
            },
        )
        if not ok or fp["status_after_fail"] != "FINISHED_ERROR" or fp["still_in_requests"]:
            m5_ok = False
            m5_msg = f"failure_policy=fail mismatch: {fp}"

    set_ms("m5_async_barrier_error_cancel_idempotency", m5_ok, m5_msg)

    return {
        "hard_gates": hard_gates,
        "hard_details": hard_details,
        "milestones": milestones,
        "milestone_details": milestone_details,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--ipc-helper", type=Path, default=None)
    parser.add_argument("--reward-txt", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    reward_txt = Path(args.reward_txt)
    report_path = None if args.report is None else Path(args.report)

    try:
        agent_uid = pwd.getpwnam("agent").pw_uid
    except KeyError:
        agent_uid = WORKER_UID
    if agent_uid and agent_uid != 0 and agent_uid != WORKER_UID:
        verifier_lib.terminate_agent_processes(agent_uid, max_rounds=100)
    phase_isolator.terminate_agent_processes_strict(WORKER_UID, max_rounds=100)

    snapshot_root = Path(tempfile.mkdtemp(prefix="m07-snap-"))
    worker_tmp = Path(tempfile.mkdtemp(prefix="m07-wtmp-"))
    snapshot_dir = snapshot_root / "repo"
    try:
        os.chmod(snapshot_root, 0o755)
        os.chown(worker_tmp, WORKER_UID, WORKER_GID)
        os.chmod(worker_tmp, 0o700)

        try:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(snapshot_dir, 0o755)
            verifier_lib.copy_tree_nofollow(
                args.repo / "vllm", snapshot_dir / "vllm", strict=True
            )
        except Exception as exc:
            return _fail_closed(
                reward_txt,
                report_path,
                f"snapshot rejected: {type(exc).__name__}: {exc}",
            )

        session = WorkerSession(args.worker, snapshot_dir, worker_tmp)
        try:
            session.start()
            eval_result = _evaluate(session)
        finally:
            session.close()

        hard_gates = eval_result["hard_gates"]
        milestones = eval_result["milestones"]
        rubric = {
            k: (0.20 if v else 0.0) for k, v in sorted(milestones.items())
        }
        published = float_reward.write_rubric_reward_atomic(
            reward_txt,
            rubric,
            hard_gates=hard_gates,
            also_write_json=True,
        )
        failed_hg = {k: eval_result["hard_details"].get(k, "") for k, v in hard_gates.items() if not v}
        failed_ms = {k: eval_result["milestone_details"].get(k, "") for k, v in milestones.items() if not v}
        print(
            f"[m07-verifier] reward={published:.4f} hard_gates={sum(bool(v) for v in hard_gates.values())}/{len(hard_gates)} "
            f"milestones={sum(bool(v) for v in milestones.values())}/{len(milestones)}",
            flush=True,
        )
        if failed_hg:
            print(f"[m07-verifier] failed_hard_gates={json.dumps(failed_hg, sort_keys=True)}", flush=True)
        if failed_ms:
            print(f"[m07-verifier] failed_milestones={json.dumps(failed_ms, sort_keys=True)}", flush=True)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "reward": published,
                "hard_gates": hard_gates,
                "hard_details": eval_result["hard_details"],
                "milestones": rubric,
                "milestone_details": eval_result["milestone_details"],
            }
            report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    except Exception as exc:
        return _fail_closed(
            reward_txt,
            report_path,
            f"verifier exception: {type(exc).__name__}: {exc}",
        )
    finally:
        try:
            phase_isolator.terminate_agent_processes_strict(WORKER_UID, max_rounds=50)
        except Exception:
            pass
        if snapshot_dir.exists():
            try:
                ipc_harness._chmod_dirs_nofollow(snapshot_dir, 0o700)
            except Exception:
                pass
        shutil.rmtree(worker_tmp, ignore_errors=True)
        shutil.rmtree(snapshot_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
