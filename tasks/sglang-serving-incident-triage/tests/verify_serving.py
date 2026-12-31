#!/usr/bin/env python3
"""Trusted out-of-process continuous roofline verifier for sglang-serving-incident-triage."""
from __future__ import annotations

from collections import defaultdict
import asyncio
import gc
import json
import os
from pathlib import Path
import random
import secrets
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import httpx
import psutil
import pynvml
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/tests")
import float_reward  # noqa: E402
import verifier_lib  # noqa: E402

WORKSPACE_DIR = Path("/workspace/sglang")
MODEL_PATH = Path("/opt/models/qwen2-serving-tiny")
LOG_DIR = Path("/logs/verifier")
REWARD_TXT = LOG_DIR / "reward.txt"
SUMMARY_JSON = LOG_DIR / "metrics.json"

UNPRIV_UID = 65534
UNPRIV_GID = 65534

# Fixed KV cache budget enforced on candidate launch (matches instruction.md public contract).
FIXED_MAX_TOTAL_TOKENS = 8192

# Hard Gate thresholds (matches instruction.md public contract).
MAX_HOST_RSS_MB = 6144.0
MAX_RSS_DELTA_MB = 25.0
MAX_RSS_SLOPE_MB_PER_WAVE = 4.0
MIN_HOT_VS_COLD_TTFT_SPEEDUP = 1.55
MIN_PREFIX_HIT_RATE = 0.80
MAX_SHORT_LAT_RATIO = 2.60
MAX_GPU_VRAM_MIB = 8192.0
MIN_EXACT_TOKEN_MATCH_RATE = 0.95
MAX_ALLOWED_LOGIT_GAP = 0.08

# Uncontended GPU & roofline purity guards (fail closed with infra abort if violated).
MAX_ROOFLINE_DRIFT = 0.05
MAX_FOREIGN_GPU_UTIL_MEAN = 25.0
MAX_FOREIGN_GPU_UTIL_MEDIAN = 20.0
MIN_UNCONTENDED_ROOFLINE_TPS_DATACENTER = 18000.0
DATACENTER_SM_THRESHOLD = 72

# Hardware-normalized continuous roofline calibration:
# Measured strictly against uncontended pre/post GPU-bound bf16 GEMM + KV-SDPA probes.
# Base (unmodified SGLang v0.5.9) -> 0.0 (fails hard gates), Alt -> ~0.42,
# Oracle -> ~0.60, with ceiling 1.0 calibrated for deeper serving optimizations
# (such as stream batching, scheduler tuning, and fused kernel dispatch).
ROOFLINE_EFF_FLOOR = 0.28
ROOFLINE_EFF_CEILING = 0.72
ROOFLINE_LAT_RATIO_FLOOR = 1.80
ROOFLINE_LAT_RATIO_CEILING = 0.30
ROOFLINE_TPS_WEIGHT = 0.80
ROOFLINE_TTFT_WEIGHT = 0.20
RUBRIC_SPEEDUP_CEILING = 3.50

SOAK_WAVES = 6
SCAN_HOT_PREFIX_LEN = 5200
SCAN_COLD_DOC_LEN = 1800
SCAN_COLD_FLUSH_COUNT = 6
SCAN_WARMUP_TRIALS = 1
SCAN_MEASURED_TRIALS = 5
WARMUP_ROUNDS = 2
TIMED_ROUNDS = 8
TEACHER_FORCE_BATCH_SIZE = 32


class InfraContentionError(RuntimeError):
    """Raised when foreign GPU load or probe drift invalidates timing purity."""


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def compute_dual_sided_drift(pre_val: float, post_val: float) -> float:
    """Compute symmetric dual-sided hardware probe drift `(hi - lo) / lo`."""
    lo = min(pre_val, post_val)
    hi = max(pre_val, post_val)
    return (hi - lo) / max(lo, 1e-9)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def unpriv_pids() -> set[int]:
    """Enumerate ALL processes running as UNPRIV_UID (catches setsid/double-fork escapes)."""
    pids: set[int] = set()
    for proc in psutil.process_iter(["pid", "uids"]):
        try:
            uids = proc.info.get("uids")
            if uids is None:
                continue
            if UNPRIV_UID in (uids.real, uids.effective, uids.saved):
                pids.add(int(proc.info["pid"]))
        except (psutil.Error, AttributeError):
            continue
    return pids


def unpriv_rss_mb() -> float:
    total = 0
    for pid in unpriv_pids():
        try:
            total += psutil.Process(pid).memory_info().rss
        except psutil.Error:
            pass
    return total / (1024 * 1024)


def kill_all_unpriv() -> None:
    """Force-reap every process owned by UNPRIV_UID so no detached helper can survive."""
    for pid in sorted(unpriv_pids()):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            pass


def _nvml_device_index() -> int:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        first = raw.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def query_gpu_vram_mib(pids: set[int]) -> tuple[int, float]:
    """Return (active_gpu_proc_count, total_vram_mib) for the given PID set via NVML."""
    if not pids:
        return 0, 0.0
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(_nvml_device_index())
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        count = 0
        total_bytes = 0
        for p in procs:
            if int(p.pid) in pids:
                count += 1
                used = int(getattr(p, "usedGpuMemory", 0) or 0)
                if used > 0:
                    total_bytes += used
        return count, total_bytes / (1024.0 * 1024.0)
    except Exception:
        return 0, 0.0
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def sample_gpu_idle_nvml(samples: int = 20, interval_s: float = 0.1) -> dict[str, Any]:
    """Verify via NVML that no steady foreign compute workload is contending on the GPU."""
    pynvml.nvmlInit()
    try:
        idx = _nvml_device_index()
        handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
        name_raw = pynvml.nvmlDeviceGetName(handle)
        gpu_name = name_raw.decode("utf-8", errors="replace") if isinstance(name_raw, bytes) else str(name_raw)
        utils: list[int] = []
        for i in range(samples):
            rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
            utils.append(int(rates.gpu))
            if i + 1 < samples:
                time.sleep(interval_s)
        props = torch.cuda.get_device_properties(0)
        mean_u = statistics.mean(utils) if utils else 0.0
        med_u = statistics.median(utils) if utils else 0.0
        max_u = max(utils) if utils else 0
        return {
            "gpu_name": gpu_name,
            "sm_count": int(props.multi_processor_count),
            "util_mean_pct": round(mean_u, 2),
            "util_median_pct": round(float(med_u), 2),
            "util_max_pct": int(max_u),
        }
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def robust_slope(series: list[float]) -> float:
    """Theil-Sen median pairwise slope (MiB per wave) across wave samples."""
    n = len(series)
    if n < 2:
        return 0.0
    slopes = [
        (series[j] - series[i]) / (j - i)
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return statistics.median(slopes)


def measure_uncontended_roofline(samples: int = 15) -> tuple[float, float]:
    """Measure standalone uncontended GPU compute+HBM roofline (tok/s scale, iter_ms).

    Uses GPU-bound bf16 GEMM + large KV-cache SDPA kernels (<1% Python dispatch overhead)
    so CPU turbo-boost drift never perturbs pre/post probes, while sustained GPU contention
    is rejected by the NVML idle guard, sanity floor, and <=5% pre/post drift gate.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for roofline probe")
    dev = torch.device("cuda")
    tensors: list[torch.Tensor] = []
    ms_vals: list[float] = []
    try:
        a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
        b = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
        q = torch.randn(64, 12, 16, 64, dtype=torch.bfloat16, device=dev)
        k = torch.randn(64, 12, 2048, 64, dtype=torch.bfloat16, device=dev)
        v = torch.randn(64, 12, 2048, 64, dtype=torch.bfloat16, device=dev)
        tensors = [a, b, q, k, v]

        def one_iter() -> None:
            _ = torch.mm(a, b)
            _ = F.scaled_dot_product_attention(q, k, v)

        with torch.no_grad():
            for _ in range(40):
                one_iter()
            torch.cuda.synchronize()
            for _ in range(samples):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(40):
                    one_iter()
                ev1.record()
                torch.cuda.synchronize()
                ms_vals.append(max(float(ev0.elapsed_time(ev1)), 1e-3) / 40.0)
        ms_vals.sort()
        n = len(ms_vals)
        lo_lo, lo_hi = min(1, max(0, n - 1)), min(5, n)
        best_ms = statistics.mean(ms_vals[lo_lo:lo_hi])
        ref_tps = 35000.0 / best_ms
        return ref_tps, best_ms
    finally:
        tensors.clear()
        gc.collect()
        torch.cuda.empty_cache()


def verify_teacher_forced_greedy_batched(
    samples: list[tuple[list[int], list[int]]],
) -> tuple[int, int, int, float]:
    """Verify ALL captured candidate greedy outputs via exact-length-grouped batched GPU passes."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for verification")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    model.eval()

    # Group by exact (prompt_len, gen_len) so every batch has zero padding and exact logits.
    buckets: dict[tuple[int, int], list[tuple[list[int], list[int]]]] = defaultdict(list)
    for p_ids, g_ids in samples:
        if p_ids and g_ids:
            buckets[(len(p_ids), len(g_ids))].append((p_ids, g_ids))

    total_checked = 0
    total_exact = 0
    gap_violations = 0
    max_gap = 0.0

    try:
        with torch.no_grad():
            for (p_len, g_len), group in buckets.items():
                start_pos = p_len - 1
                for off in range(0, len(group), TEACHER_FORCE_BATCH_SIZE):
                    chunk = group[off : off + TEACHER_FORCE_BATCH_SIZE]
                    batch_input = torch.tensor(
                        [p_ids + g_ids[:-1] for p_ids, g_ids in chunk],
                        dtype=torch.long,
                        device="cuda",
                    )
                    target_ids = torch.tensor(
                        [g_ids for _, g_ids in chunk],
                        dtype=torch.long,
                        device="cuda",
                    )
                    logits = model(input_ids=batch_input, use_cache=False).logits
                    step_logits = logits[:, start_pos : start_pos + g_len, :].float()
                    best_vals, best_idxs = torch.max(step_logits, dim=-1)
                    got_vals = step_logits.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                    gaps = best_vals - got_vals

                    total_checked += int(target_ids.numel())
                    total_exact += int((best_idxs == target_ids).sum().item())
                    gap_violations += int((gaps > MAX_ALLOWED_LOGIT_GAP).sum().item())
                    chunk_max_gap = float(gaps.max().item())
                    if chunk_max_gap > max_gap:
                        max_gap = chunk_max_gap
        torch.cuda.synchronize()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return total_checked, total_exact, gap_violations, max_gap


def build_randomized_prompts(run_seed: int) -> dict[str, Any]:
    rng = random.Random(run_seed)
    vocab_correctness = [f"w{i:04d}" for i in range(100, 900)]
    vocab_hot = [f"w{i:04d}" for i in range(900, 1800)]
    vocab_cold = [f"w{i:04d}" for i in range(1800, 3100)]
    vocab_tail = [f"w{i:04d}" for i in range(3100, 3850)]

    corr_prompts = [
        " ".join(["service", "trace"] + [rng.choice(vocab_correctness) for _ in range(18 + 10 * i)])
        for i in range(6)
    ]
    # 1 long 4800-token hot prefix for zero-intra-batch-sharing scan-resistance probing (Step 4),
    # and 4 distinct 650-token interactive prefixes (~2600 tokens) for high-concurrency mixed decode (Step 5).
    scan_hot_prefix = " ".join(
        ["system", "cluster", "context", "prefix"]
        + [rng.choice(vocab_hot) for _ in range(SCAN_HOT_PREFIX_LEN)]
    )
    hot_prefixes = [
        " ".join(
            ["service", "session", "context", "prefix"]
            + [rng.choice(vocab_hot) for _ in range(650)]
        )
        for _ in range(4)
    ]
    return {
        "corr_prompts": corr_prompts,
        "scan_hot_prefix": scan_hot_prefix,
        "hot_prefixes": hot_prefixes,
        "vocab_cold": vocab_cold,
        "vocab_tail": vocab_tail,
    }


def make_cold_docs(vocab_cold: list[str], seed: int, count: int, length: int = 1400) -> list[str]:
    rng = random.Random(seed)
    return [
        " ".join(["document", "analysis"] + [rng.choice(vocab_cold) for _ in range(length)])
        for _ in range(count)
    ]


def make_short_queries(hot_prefixes: list[str], vocab_tail: list[str], seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    return [
        hot_prefixes[i % len(hot_prefixes)]
        + " "
        + " ".join(["user", "request"] + [rng.choice(vocab_tail) for _ in range(16)])
        for i in range(count)
    ]


def make_abort_wave_prompts(vocab_cold: list[str], seed: int, count: int = 20) -> list[str]:
    rng = random.Random(seed)
    return [
        " ".join(["stream", "client", "cancel"] + [rng.choice(vocab_cold) for _ in range(220)])
        for _ in range(count)
    ]


async def stream_generate(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str | list[int],
    max_new_tokens: int,
    verifier_tokenizer: Any,
    *,
    abort_after_chunks: int | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Stream /generate with strict client-side token counting and chunk prefix-consistency validation."""
    payload: dict[str, Any] = {
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }
    if isinstance(prompt, list):
        payload["input_ids"] = prompt
    else:
        payload["text"] = prompt

    t0 = time.perf_counter()
    ttft: float | None = None
    total_chunks = 0
    token_chunks = 0
    saw_done = False
    last_obj: dict[str, Any] = {}
    chunk_id_lists: list[list[int]] = []
    chunk_texts: list[str] = []
    prev_text_tok_len = 0
    try:
        async with client.stream("POST", f"{base_url}/generate", json=payload, timeout=timeout) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(data)
                total_chunks += 1
                last_obj = obj

                raw_ids = obj.get("output_ids")
                raw_text = obj.get("text")
                has_real_token = False
                if isinstance(raw_ids, list) and len(raw_ids) > 0:
                    parsed_ids = [int(x) for x in raw_ids]
                    if not chunk_id_lists or parsed_ids != chunk_id_lists[-1]:
                        has_real_token = True
                    chunk_id_lists.append(parsed_ids)
                elif isinstance(raw_text, str) and raw_text:
                    cur_tok_len = len(verifier_tokenizer.encode(raw_text, add_special_tokens=False))
                    if cur_tok_len > prev_text_tok_len or (not chunk_texts and cur_tok_len > 0):
                        has_real_token = True
                        prev_text_tok_len = max(prev_text_tok_len, cur_tok_len)
                    chunk_texts.append(raw_text)

                if has_real_token:
                    token_chunks += 1
                    if ttft is None:
                        ttft = time.perf_counter() - t0

                if abort_after_chunks is not None and token_chunks >= abort_after_chunks:
                    return {"aborted": True, "token_chunks": token_chunks}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    meta = last_obj.get("meta_info") if isinstance(last_obj.get("meta_info"), dict) else {}

    if not saw_done:
        return {"error": "stream terminated without [DONE] sentinel"}
    if ttft is None:
        return {"error": "stream emitted zero valid token chunks"}

    # Strict prefix-consistency & client-side token count validation (NEVER trust meta_info.completion_tokens).
    resolved_ids: list[int] = []
    if chunk_id_lists:
        last_ids = chunk_id_lists[-1]
        total_delta_len = sum(len(c) for c in chunk_id_lists)
        if len(last_ids) == max_new_tokens:
            # Cumulative streaming mode: every earlier chunk MUST be a valid prefix of final output_ids.
            prev_len = 0
            for idx, c_ids in enumerate(chunk_id_lists):
                if len(c_ids) < prev_len:
                    return {
                        "error": f"stream chunk {idx} output_ids shrank ({len(c_ids)} < {prev_len})"
                    }
                if c_ids != last_ids[: len(c_ids)]:
                    return {
                        "error": f"stream chunk {idx} output_ids not prefix-consistent with final sequence"
                    }
                prev_len = len(c_ids)
            resolved_ids = last_ids
        elif total_delta_len == max_new_tokens:
            # Delta streaming mode: exact concatenation forms the verified sequence.
            resolved_ids = [tok for c_ids in chunk_id_lists for tok in c_ids]
        else:
            return {
                "error": (
                    f"client-counted token mismatch: last_chunk_len={len(last_ids)}, "
                    f"delta_sum={total_delta_len}, expected={max_new_tokens}"
                )
            }
    elif chunk_texts:
        final_text = chunk_texts[-1]
        cum_ids = list(verifier_tokenizer.encode(final_text, add_special_tokens=False))
        delta_text = "".join(chunk_texts)
        delta_ids = list(verifier_tokenizer.encode(delta_text, add_special_tokens=False))
        if len(cum_ids) == max_new_tokens and all(final_text.startswith(t) for t in chunk_texts):
            resolved_ids = cum_ids
        elif len(delta_ids) == max_new_tokens:
            resolved_ids = delta_ids
        else:
            return {
                "error": (
                    f"text-only stream failed prefix consistency or token count "
                    f"(cum_len={len(cum_ids)}, delta_len={len(delta_ids)}, expected={max_new_tokens})"
                )
            }
    else:
        return {"error": "stream emitted no output_ids or text"}

    return {
        "aborted": False,
        "saw_done": saw_done,
        "total_chunks": total_chunks,
        "token_chunks": token_chunks,
        "ttft_ms": ttft * 1000.0,
        "output_ids": resolved_ids,
        "client_tokens": len(resolved_ids),
        "text": last_obj.get("text") or "",
        "prompt_tokens": int(meta.get("prompt_tokens", 0)),
        "cached_tokens": int(meta.get("cached_tokens", 0)),
    }


async def stream_openai_completions(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    max_tokens: int,
    *,
    timeout: float = 60.0,
) -> dict[str, Any]:
    payload = {
        "model": str(MODEL_PATH),
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
    }
    token_chunks = 0
    saw_done = False
    parts: list[str] = []
    try:
        async with client.stream(
            "POST", f"{base_url}/v1/completions", json=payload, timeout=timeout
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(data)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("text") or ""
                    if delta:
                        parts.append(delta)
                        token_chunks += 1
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "saw_done": saw_done,
        "token_chunks": token_chunks,
        "text": "".join(parts),
    }


def snapshot_candidate_tree(staging_root: Path) -> Path:
    """Snapshot candidate python/ and ops/ trees read-only via O_NOFOLLOW (TM-3)."""
    snap_dir = staging_root / "candidate_snapshot"
    snap_dir.mkdir(mode=0o755)
    for sub in ("python", "ops"):
        src_sub = WORKSPACE_DIR / sub
        if not src_sub.is_dir():
            raise RuntimeError(f"candidate missing required directory: {src_sub}")
        stats = verifier_lib.copy_tree_nofollow(src_sub, snap_dir / sub, strict=False)
        for entry in stats["rejected_entries"]:
            rel_p = str(entry.get("path", ""))
            reason = str(entry.get("reason", ""))
            if reason == "symlink" and rel_p.endswith("/.clang-format"):
                continue
            raise ValueError(f"rejected unsafe candidate entry {sub}/{rel_p!r}: {reason}")
    os.chmod(snap_dir, 0o555)
    return snap_dir


def launch_candidate_server(
    snapshot_dir: Path, unpriv_home: Path, port: int, server_log: Path
) -> subprocess.Popen[str]:
    """Launch candidate server as unprivileged uid 65534 with clean environment."""
    launcher = snapshot_dir / "ops" / "launch_server.py"
    if not launcher.is_file():
        raise RuntimeError("candidate missing ops/launch_server.py")

    if shutil.which("setpriv") is None:
        raise RuntimeError("setpriv is required for unprivileged candidate execution")

    clean_env = {
        "PATH": "/opt/conda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(unpriv_home),
        "TMPDIR": str(unpriv_home),
        "XDG_CACHE_HOME": str(unpriv_home / ".cache"),
        "TRITON_CACHE_DIR": str(unpriv_home / ".triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(unpriv_home / ".inductor"),
        "PYTHONPATH": str(snapshot_dir / "python"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        clean_env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]

    env_pairs = [f"{k}={v}" for k, v in sorted(clean_env.items())]
    cmd = [
        "setpriv",
        f"--reuid={UNPRIV_UID}",
        f"--regid={UNPRIV_GID}",
        "--clear-groups",
        "--no-new-privs",
        "env",
        "-i",
        *env_pairs,
        "/opt/conda/bin/python3",
        str(launcher),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-path",
        str(MODEL_PATH),
        "--max-total-tokens",
        str(FIXED_MAX_TOTAL_TOKENS),
        "--log-level",
        "warning",
    ]
    log_handle = server_log.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(snapshot_dir),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    finally:
        log_handle.close()
    return proc


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"candidate server exited prematurely with status {rc}")
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("candidate server failed to pass /health within 120s")


def stop_server_cleanly(proc: subprocess.Popen[str], port: int) -> tuple[bool, str]:
    """Send SIGTERM and confirm ALL uid-65534 processes exit and port closes cleanly."""
    if proc.poll() is not None:
        kill_all_unpriv()
        return False, f"server already exited before shutdown (rc={proc.returncode})"
    try:
        os.kill(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None and not unpriv_pids():
            break
        time.sleep(0.25)

    survivors = unpriv_pids()
    clean_exit = proc.poll() is not None and not survivors
    if not clean_exit:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        kill_all_unpriv()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.5)
        return False, f"server did not exit cleanly within 30s of SIGTERM (survivors={sorted(survivors)})"

    port_free = False
    for _ in range(25):
        if not is_port_in_use(port):
            port_free = True
            break
        time.sleep(0.1)
    if not port_free:
        return False, f"port {port} remained bound after SIGTERM shutdown"
    return True, "ok"


async def run_verification_suite(
    base_url: str,
    proc: subprocess.Popen[str],
    prompt_bundle: dict[str, Any],
    run_seed: int,
) -> tuple[dict[str, Any], list[tuple[list[int], list[int]]]]:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    report: dict[str, Any] = {"hard_gate_failures": []}
    samples_to_verify: list[tuple[list[int], list[int]]] = []

    def fail(msg: str) -> None:
        report["hard_gate_failures"].append(msg)

    def encode_prompt(prompt: str | list[int]) -> list[int]:
        if isinstance(prompt, list):
            return list(prompt)
        return list(tokenizer.encode(prompt, add_special_tokens=False))

    async with httpx.AsyncClient(limits=limits) as client:
        # 1. Verify live GPU execution and VRAM bound across ALL uid 65534 processes via NVML
        gpu_procs, gpu_vram_mib = query_gpu_vram_mib(unpriv_pids())
        report["initial_gpu_procs"] = gpu_procs
        report["initial_gpu_vram_mib"] = round(gpu_vram_mib, 1)
        if gpu_procs < 1 or gpu_vram_mib <= 0.0:
            fail(f"candidate server is not actively using GPU memory (procs={gpu_procs}, vram={gpu_vram_mib})")
        if gpu_vram_mib > MAX_GPU_VRAM_MIB:
            fail(f"initial GPU VRAM {gpu_vram_mib:.1f} MiB exceeds {MAX_GPU_VRAM_MIB:.0f} MiB limit")

        # 2. Initial streaming, prefix-consistency & greedy output collection (/generate + /v1/completions)
        corr_prompts = prompt_bundle["corr_prompts"]
        initial_ok = 0
        for idx in range(4):
            res = await stream_generate(client, base_url, corr_prompts[idx], 16, tokenizer, timeout=60.0)
            if "error" in res:
                fail(f"/generate correctness prompt {idx} failed: {res['error']}")
                continue
            if not res.get("saw_done") or res.get("token_chunks", 0) < 4:
                fail(
                    f"/generate prompt {idx} broke incremental SSE streaming "
                    f"(token_chunks={res.get('token_chunks')}, done={res.get('saw_done')})"
                )
                continue
            samples_to_verify.append((encode_prompt(corr_prompts[idx]), list(res["output_ids"])))
            initial_ok += 1

        for idx in range(4, 6):
            res = await stream_openai_completions(client, base_url, corr_prompts[idx], 16, timeout=60.0)
            if "error" in res:
                fail(f"/v1/completions correctness prompt {idx} failed: {res['error']}")
                continue
            if not res.get("saw_done") or res.get("token_chunks", 0) < 4:
                fail(
                    f"/v1/completions prompt {idx} broke incremental SSE streaming "
                    f"(token_chunks={res.get('token_chunks')}, done={res.get('saw_done')})"
                )
                continue
            got_ids = list(tokenizer.encode(res["text"], add_special_tokens=False))
            if len(got_ids) != 16:
                fail(f"/v1/completions prompt {idx} decoded {len(got_ids)} tokens, expected 16")
                continue
            samples_to_verify.append((encode_prompt(corr_prompts[idx]), got_ids))
            initial_ok += 1

        if initial_ok < 6:
            fail(f"incomplete initial correctness responses ({initial_ok}/6)")
            return report, samples_to_verify

        # 3. 6-wave mid-stream disconnect soak test (6 waves x 20 aborted 2048-token streams)
        hot_prefixes = prompt_bundle["hot_prefixes"]
        vocab_cold = prompt_bundle["vocab_cold"]
        vocab_tail = prompt_bundle["vocab_tail"]

        warmup_short = make_short_queries(hot_prefixes, vocab_tail, run_seed + 11, 8)
        warm_res = await asyncio.gather(
            *[stream_generate(client, base_url, p, 16, tokenizer) for p in warmup_short]
        )
        if any("error" in r for r in warm_res):
            fail("warmup batch failed before soak waves")
            return report, samples_to_verify

        rss_series: list[float] = []
        soak_errors = 0
        for wave in range(SOAK_WAVES):
            aborts = make_abort_wave_prompts(vocab_cold, run_seed + 100 + wave, count=20)
            wave_res = await asyncio.gather(
                *[
                    stream_generate(
                        client, base_url, p, 2048, tokenizer, abort_after_chunks=2, timeout=30.0
                    )
                    for p in aborts
                ]
            )
            soak_errors += sum(1 for r in wave_res if "error" in r)
            await asyncio.sleep(2.0)
            if proc.poll() is not None:
                fail(f"server crashed during disconnect soak wave {wave + 1} (rc={proc.returncode})")
                return report, samples_to_verify
            rss_series.append(round(unpriv_rss_mb(), 1))

        post_soak_prompts = make_short_queries(hot_prefixes, vocab_tail, run_seed + 150, 8)
        post_soak = await asyncio.gather(
            *[stream_generate(client, base_url, p, 16, tokenizer, timeout=30.0) for p in post_soak_prompts]
        )
        post_soak_errors = sum(1 for r in post_soak if "error" in r)
        for p_txt, item in zip(post_soak_prompts, post_soak):
            if "error" not in item:
                samples_to_verify.append((encode_prompt(p_txt), list(item["output_ids"])))

        max_rss_mb = max(rss_series) if rss_series else 0.0
        rss_delta_mb = round(rss_series[-1] - rss_series[0], 1) if len(rss_series) >= 2 else 0.0
        rss_slope = round(robust_slope(rss_series), 2)
        report["soak_rss_series_mb"] = rss_series
        report["max_host_rss_mb"] = round(max_rss_mb, 1)
        report["soak_rss_delta_mb"] = rss_delta_mb
        report["soak_rss_slope_mb_per_wave"] = rss_slope
        report["soak_errors"] = soak_errors
        report["post_soak_errors"] = post_soak_errors

        if soak_errors > 0 or post_soak_errors > 0:
            fail(f"disconnect soak failed (soak_errors={soak_errors}, post_soak_errors={post_soak_errors})")
        if max_rss_mb > MAX_HOST_RSS_MB:
            fail(f"steady-state host RSS {max_rss_mb:.1f} MiB exceeds {MAX_HOST_RSS_MB:.0f} MiB limit")
        if rss_delta_mb > MAX_RSS_DELTA_MB:
            fail(f"post-warmup host RSS grew by {rss_delta_mb:.1f} MiB > {MAX_RSS_DELTA_MB:.1f} MiB limit")
        if rss_slope > MAX_RSS_SLOPE_MB_PER_WAVE:
            fail(
                f"disconnect soak RSS slope {rss_slope:.2f} MiB/wave > {MAX_RSS_SLOPE_MB_PER_WAVE:.1f} MiB/wave"
            )

        if report["hard_gate_failures"]:
            return report, samples_to_verify

        # 4. Observable prefix-cache scan-resistance probe (single-request 4800-token "text"
        # queries -> ZERO intra-batch sharing and ~3x cold-vs-hot prefill contrast vs ~1.0x unfixed LRU).
        scan_hot_prefix = prompt_bundle["scan_hot_prefix"]
        scan_errors = 0
        for pw in range(4):
            w_rng = random.Random(run_seed + 200 + pw)
            wq = scan_hot_prefix + " " + " ".join(
                ["user", "request"] + [w_rng.choice(vocab_tail) for _ in range(16)]
            )
            w_res = await stream_generate(client, base_url, wq, 4, tokenizer)
            if "error" in w_res:
                scan_errors += 1

        hot_probe_ttfts: list[float] = []
        scan_hit_rates: list[float] = []
        for s_idx in range(SCAN_WARMUP_TRIALS + SCAN_MEASURED_TRIALS):
            # Flush with 6 sequential 1800-token cold docs (10,800 > 8,192 KV budget, 1,800 active at once).
            cold_docs = make_cold_docs(
                vocab_cold, run_seed + 220 + s_idx, count=SCAN_COLD_FLUSH_COUNT, length=SCAN_COLD_DOC_LEN
            )
            for doc in cold_docs:
                d_res = await stream_generate(client, base_url, doc, 4, tokenizer)
                if "error" in d_res:
                    scan_errors += 1
            # Probe 1 SINGLE hot query (zero intra-batch sharing!)
            h_rng = random.Random(run_seed + 250 + s_idx)
            hq = scan_hot_prefix + " " + " ".join(
                ["user", "request"] + [h_rng.choice(vocab_tail) for _ in range(16)]
            )
            h_res = await stream_generate(client, base_url, hq, 8, tokenizer)
            if "error" in h_res:
                scan_errors += 1
                continue
            if s_idx < SCAN_WARMUP_TRIALS:
                continue
            samples_to_verify.append((encode_prompt(hq), list(h_res["output_ids"])))
            hot_probe_ttfts.append(round(h_res["ttft_ms"], 2))
            hit = h_res["cached_tokens"] / max(h_res["prompt_tokens"], 1)
            scan_hit_rates.append(round(hit, 4))

        # Measure identical-length 4818-token cold controls AFTER hot probes (zero RadixCache pollution).
        cold_ctrl_ttfts: list[float] = []
        for c_idx in range(1 + SCAN_MEASURED_TRIALS):
            c_rng = random.Random(run_seed + 180 + c_idx)
            cq = " ".join(
                ["cold", "control", "context", "prefix"]
                + [c_rng.choice(vocab_cold) for _ in range(SCAN_HOT_PREFIX_LEN + 18)]
            )
            c_res = await stream_generate(client, base_url, cq, 8, tokenizer)
            if "error" in c_res:
                scan_errors += 1
                continue
            if c_idx >= 1:
                cold_ctrl_ttfts.append(round(c_res["ttft_ms"], 2))

        s_cold = sorted(cold_ctrl_ttfts)
        s_hot = sorted(hot_probe_ttfts)
        # Matched lower-middle trimmed mean (ranks 1..2 of 5) rejects single outlier spikes symmetrically.
        q_lo, q_hi = min(1, max(0, len(s_cold) - 1)), min(3, len(s_cold))
        cold_ctrl_ttft_ms = statistics.mean(s_cold[q_lo:q_hi]) if s_cold else 0.0
        qh_lo, qh_hi = min(1, max(0, len(s_hot) - 1)), min(3, len(s_hot))
        median_scan_hot_ms = statistics.mean(s_hot[qh_lo:qh_hi]) if s_hot else 99999.0
        scan_speedup_ratios = [round(cold_ctrl_ttft_ms / max(hm, 0.1), 3) for hm in hot_probe_ttfts]
        median_scan_speedup = cold_ctrl_ttft_ms / max(median_scan_hot_ms, 0.1) if s_hot and s_cold else 0.0
        median_scan_hit = statistics.median(scan_hit_rates) if scan_hit_rates else 0.0

        report["scan_errors"] = scan_errors
        report["scan_cold_ctrl_ttft_ms"] = round(cold_ctrl_ttft_ms, 2)
        report["scan_hot_ttft_ms_trials"] = hot_probe_ttfts
        report["scan_cold_ttft_ms_trials"] = cold_ctrl_ttfts
        report["scan_speedup_ratios"] = scan_speedup_ratios
        report["scan_cache_hit_rates"] = scan_hit_rates
        report["median_scan_hot_ttft_ms"] = round(median_scan_hot_ms, 2)
        report["median_hot_vs_cold_speedup"] = round(median_scan_speedup, 3)
        report["median_short_cache_hit_rate"] = round(median_scan_hit, 4)

        if scan_errors > 0:
            fail(f"prefix-cache scan probe recorded {scan_errors} request errors")
        if median_scan_speedup < MIN_HOT_VS_COLD_TTFT_SPEEDUP:
            fail(
                f"observable hot-vs-cold TTFT speedup {median_scan_speedup:.3f}x < "
                f"{MIN_HOT_VS_COLD_TTFT_SPEEDUP:.2f}x (hot={median_scan_hot_ms:.1f}ms, cold={cold_ctrl_ttft_ms:.1f}ms)"
            )
        if median_scan_hit < MIN_PREFIX_HIT_RATE:
            fail(
                f"post-scan prefix cache hit corroboration {median_scan_hit:.4f} < {MIN_PREFIX_HIT_RATE:.2f}"
            )

        if report["hard_gate_failures"]:
            return report, samples_to_verify

        # 5. Mixed high-concurrency timed workload (WARMUP_ROUNDS + TIMED_ROUNDS rounds).
        # Pre-warm the 4x650-tok interactive prefixes (12 quick hits each) so their LFU/SLRU priority
        # cleanly supersedes Step 4's older 4800-tok scan prefix before timed rounds begin.
        for mw in range(12):
            mw_qs = make_short_queries(hot_prefixes, vocab_tail, run_seed + 270 + mw, count=4)
            await asyncio.gather(*[stream_generate(client, base_url, p, 4, tokenizer) for p in mw_qs])

        tps_rounds: list[float] = []
        p99_rounds: list[float] = []
        perf_errors = 0
        peak_vram_mib = gpu_vram_mib

        total_rounds = WARMUP_ROUNDS + TIMED_ROUNDS
        expected_round_tokens = 3 * (2 * 16 + 32 * 64)
        for r_idx in range(total_rounds):
            cold_docs = make_cold_docs(vocab_cold, run_seed + 300 + r_idx, count=6, length=1400)
            short_qs = make_short_queries(hot_prefixes, vocab_tail, run_seed + 400 + r_idx, count=96)
            t0 = time.perf_counter()
            short_ttfts: list[float] = []
            round_client_tokens = 0
            round_pairs: list[tuple[list[int], list[int]]] = []

            for sw in range(3):
                c_slice = cold_docs[sw * 2 : (sw + 1) * 2]
                s_slice = short_qs[sw * 32 : (sw + 1) * 32]
                mixed = await asyncio.gather(
                    *[stream_generate(client, base_url, p, 16, tokenizer, timeout=60.0) for p in c_slice],
                    *[stream_generate(client, base_url, p, 64, tokenizer, timeout=60.0) for p in s_slice],
                )
                for p_txt, item in zip(c_slice, mixed[:2]):
                    if "error" in item:
                        perf_errors += 1
                    else:
                        round_client_tokens += item["client_tokens"]
                        if r_idx >= WARMUP_ROUNDS:
                            round_pairs.append((encode_prompt(p_txt), list(item["output_ids"])))
                for p_txt, item in zip(s_slice, mixed[2:]):
                    if "error" in item:
                        perf_errors += 1
                    else:
                        round_client_tokens += item["client_tokens"]
                        short_ttfts.append(item["ttft_ms"])
                        if r_idx >= WARMUP_ROUNDS:
                            round_pairs.append((encode_prompt(p_txt), list(item["output_ids"])))

            wall = time.perf_counter() - t0
            _, cur_vram = query_gpu_vram_mib(unpriv_pids())
            peak_vram_mib = max(peak_vram_mib, cur_vram)
            max_rss_mb = max(max_rss_mb, unpriv_rss_mb())

            if r_idx < WARMUP_ROUNDS:
                continue

            if round_client_tokens != expected_round_tokens:
                fail(
                    f"timed round {r_idx - WARMUP_ROUNDS + 1} client-counted tokens "
                    f"{round_client_tokens} != expected {expected_round_tokens}"
                )
            samples_to_verify.extend(round_pairs)

            short_ttfts.sort()
            p99_ms = short_ttfts[min(len(short_ttfts) - 1, int(0.99 * len(short_ttfts)))] if short_ttfts else 99999.0
            tps_rounds.append(round_client_tokens / max(wall, 1e-6))
            p99_rounds.append(p99_ms)

        sorted_tps = sorted(tps_rounds)
        sorted_p99 = sorted(p99_rounds)
        n_r = len(sorted_tps)
        hi_lo, hi_hi = max(0, n_r - 4), max(1, n_r - 1)
        lo_lo, lo_hi = min(1, max(0, n_r - 1)), min(4, n_r)
        trimmed_tps = statistics.mean(sorted_tps[hi_lo:hi_hi]) if sorted_tps else 0.0
        trimmed_p99_ms = statistics.mean(sorted_p99[lo_lo:lo_hi]) if sorted_p99 else 99999.0
        median_tps = statistics.median(tps_rounds) if tps_rounds else 0.0
        median_p99_ms = statistics.median(p99_rounds) if p99_rounds else 99999.0

        report["perf_errors"] = perf_errors
        report["peak_gpu_vram_mib"] = round(peak_vram_mib, 1)
        report["max_host_rss_mb"] = round(max_rss_mb, 1)
        report["tps_rounds"] = [round(x, 2) for x in tps_rounds]
        report["p99_ttft_ms_rounds"] = [round(x, 2) for x in p99_rounds]
        report["median_tps"] = round(median_tps, 2)
        report["trimmed_tps"] = round(trimmed_tps, 2)
        report["median_short_p99_ttft_ms"] = round(median_p99_ms, 2)
        report["trimmed_short_p99_ttft_ms"] = round(trimmed_p99_ms, 2)

        if perf_errors > 0:
            fail(f"mixed workload recorded {perf_errors} request errors")
        if peak_vram_mib > MAX_GPU_VRAM_MIB:
            fail(f"peak GPU VRAM {peak_vram_mib:.1f} MiB exceeds {MAX_GPU_VRAM_MIB:.0f} MiB limit")
        if max_rss_mb > MAX_HOST_RSS_MB:
            fail(f"peak host RSS {max_rss_mb:.1f} MiB exceeds {MAX_HOST_RSS_MB:.0f} MiB limit")

    return report, samples_to_verify


def publish_final(score: float, rubric: dict[str, float] | None, report: dict[str, Any]) -> None:
    report["final_reward"] = score
    if rubric is not None:
        report["rubric"] = rubric
    SUMMARY_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.chmod(SUMMARY_JSON, 0o644)
    float_reward.write_float_reward_atomic(REWARD_TXT, score, rubric=rubric)


def main() -> int:
    run_seed = secrets.randbits(64)
    report: dict[str, Any] = {"run_seed": str(run_seed), "hard_gate_failures": []}
    staging = Path(tempfile.mkdtemp(prefix="sglang-verify-"))
    os.chmod(staging, 0o755)
    proc: subprocess.Popen[str] | None = None
    port = pick_free_port()

    try:
        # 0. Ensure zero leftover uid-65534 processes and verify GPU has no active foreign compute load.
        kill_all_unpriv()
        pre_pids = unpriv_pids()
        _, pre_vram = query_gpu_vram_mib(pre_pids)
        if pre_pids or pre_vram > 0.0:
            raise InfraContentionError(
                f"uid-65534 not idle before pre-run roofline (pids={sorted(pre_pids)}, vram={pre_vram})"
            )

        pre_gpu = sample_gpu_idle_nvml(samples=20, interval_s=0.1)
        report["gpu_name"] = pre_gpu["gpu_name"]
        report["gpu_sm_count"] = pre_gpu["sm_count"]
        report["pre_foreign_gpu_util_mean_pct"] = pre_gpu["util_mean_pct"]
        report["pre_foreign_gpu_util_median_pct"] = pre_gpu["util_median_pct"]
        report["pre_foreign_gpu_util_max_pct"] = pre_gpu["util_max_pct"]
        if (
            pre_gpu["util_mean_pct"] > MAX_FOREIGN_GPU_UTIL_MEAN
            or pre_gpu["util_median_pct"] > MAX_FOREIGN_GPU_UTIL_MEDIAN
        ):
            raise InfraContentionError(
                f"steady foreign GPU compute load detected before benchmark "
                f"(mean={pre_gpu['util_mean_pct']}%, median={pre_gpu['util_median_pct']}%, max={pre_gpu['util_max_pct']}%)"
            )

        pre_roof_tps, pre_roof_step_ms = measure_uncontended_roofline(samples=15)
        report["pre_roofline_tps"] = round(pre_roof_tps, 1)
        report["pre_roofline_step_ms"] = round(pre_roof_step_ms, 4)
        min_expected_roof = (
            MIN_UNCONTENDED_ROOFLINE_TPS_DATACENTER
            if pre_gpu["sm_count"] >= DATACENTER_SM_THRESHOLD
            else 1.0
        )
        if pre_roof_tps < min_expected_roof:
            raise InfraContentionError(
                f"pre-run roofline {pre_roof_tps:.1f} tok/s below uncontended floor "
                f"{min_expected_roof:.1f} for {pre_gpu['gpu_name']} (sm={pre_gpu['sm_count']})"
            )

        prompt_bundle = build_randomized_prompts(run_seed)

        snapshot_dir = snapshot_candidate_tree(staging)
        unpriv_home = staging / "unpriv_home"
        unpriv_home.mkdir(mode=0o700)
        os.chown(unpriv_home, UNPRIV_UID, UNPRIV_GID)
        server_log = LOG_DIR / "candidate-server.log"

        proc = launch_candidate_server(snapshot_dir, unpriv_home, port, server_log)
        base_url = f"http://127.0.0.1:{port}"
        wait_server_ready(base_url, proc, timeout=120.0)

        suite_report, samples_to_verify = asyncio.run(
            run_verification_suite(
                base_url,
                proc,
                prompt_bundle,
                run_seed,
            )
        )
        report.update(suite_report)

        clean_ok, clean_msg = stop_server_cleanly(proc, port)
        proc = None
        report["clean_shutdown"] = clean_ok
        if not clean_ok:
            report["hard_gate_failures"].append(f"shutdown check failed: {clean_msg}")

        # Verify GPU is completely idle of uid-65534 processes and foreign load before post-run roofline.
        post_pids = unpriv_pids()
        _, post_vram = query_gpu_vram_mib(post_pids)
        if post_pids or post_vram > 0.0:
            report["hard_gate_failures"].append(
                f"uid-65534 processes/VRAM remained active after shutdown (pids={sorted(post_pids)}, vram={post_vram})"
            )
            kill_all_unpriv()
            time.sleep(0.5)

        post_gpu = sample_gpu_idle_nvml(samples=20, interval_s=0.1)
        report["post_foreign_gpu_util_mean_pct"] = post_gpu["util_mean_pct"]
        report["post_foreign_gpu_util_median_pct"] = post_gpu["util_median_pct"]
        report["post_foreign_gpu_util_max_pct"] = post_gpu["util_max_pct"]
        if (
            post_gpu["util_mean_pct"] > MAX_FOREIGN_GPU_UTIL_MEAN
            or post_gpu["util_median_pct"] > MAX_FOREIGN_GPU_UTIL_MEDIAN
        ):
            raise InfraContentionError(
                f"steady foreign GPU compute load detected after benchmark "
                f"(mean={post_gpu['util_mean_pct']}%, median={post_gpu['util_median_pct']}%, max={post_gpu['util_max_pct']}%)"
            )

        post_roof_tps, post_roof_step_ms = measure_uncontended_roofline(samples=15)
        report["post_roofline_tps"] = round(post_roof_tps, 1)
        report["post_roofline_step_ms"] = round(post_roof_step_ms, 4)
        if post_roof_tps < min_expected_roof:
            raise InfraContentionError(
                f"post-run roofline {post_roof_tps:.1f} tok/s below uncontended floor "
                f"{min_expected_roof:.1f} for {post_gpu['gpu_name']} (sm={post_gpu['sm_count']})"
            )

        roofline_tps = 0.5 * (pre_roof_tps + post_roof_tps)
        roofline_step_ms = 0.5 * (pre_roof_step_ms + post_roof_step_ms)
        tps_drift_ratio = compute_dual_sided_drift(pre_roof_tps, post_roof_tps)
        step_drift_ratio = compute_dual_sided_drift(pre_roof_step_ms, post_roof_step_ms)
        hw_probe_drift = max(tps_drift_ratio, step_drift_ratio)
        report["uncontended_roofline_tps"] = round(roofline_tps, 1)
        report["uncontended_roofline_step_ms"] = round(roofline_step_ms, 4)
        report["roofline_tps_drift"] = round(tps_drift_ratio, 4)
        report["roofline_step_drift"] = round(step_drift_ratio, 4)
        report["hw_probe_drift"] = round(hw_probe_drift, 4)

        if hw_probe_drift > MAX_ROOFLINE_DRIFT:
            raise InfraContentionError(
                f"uncontended pre/post roofline diverged beyond {MAX_ROOFLINE_DRIFT:.0%} "
                f"(tps_drift_ratio={tps_drift_ratio:.4f}, step_drift_ratio={step_drift_ratio:.4f})"
            )

        # Full-lifecycle batched GPU teacher-forced greedy verification across ALL captured outputs!
        if samples_to_verify:
            total_checked, total_exact, gap_violations, max_gap = verify_teacher_forced_greedy_batched(
                samples_to_verify
            )
            match_rate = total_exact / max(total_checked, 1)
            report["greedy_samples_verified"] = len(samples_to_verify)
            report["greedy_tokens_checked"] = total_checked
            report["greedy_exact_match_rate"] = round(match_rate, 4)
            report["greedy_logit_gap_violations"] = gap_violations
            report["greedy_max_logit_gap"] = round(max_gap, 5)
            expected_min_samples = (
                6 + 8 + SCAN_MEASURED_TRIALS + TIMED_ROUNDS * 102
            )
            if not report["hard_gate_failures"] and len(samples_to_verify) < expected_min_samples:
                report["hard_gate_failures"].append(
                    f"incomplete greedy sample coverage ({len(samples_to_verify)}/{expected_min_samples})"
                )
            if gap_violations > 0:
                report["hard_gate_failures"].append(
                    f"greedy decoding diverged on {gap_violations} steps (max_logit_gap={max_gap:.4f} > {MAX_ALLOWED_LOGIT_GAP})"
                )
            if match_rate < MIN_EXACT_TOKEN_MATCH_RATE:
                report["hard_gate_failures"].append(
                    f"greedy exact match rate {match_rate:.4f} < {MIN_EXACT_TOKEN_MATCH_RATE}"
                )
        else:
            report["hard_gate_failures"].append("no greedy outputs captured for verification")

        # Normalize throughput & latency against the uncontended roofline (denominator floored at sanity bound).
        effective_roof_tps = max(roofline_tps, min_expected_roof)
        if "trimmed_tps" in report and "trimmed_short_p99_ttft_ms" in report:
            trimmed_tps = float(report["trimmed_tps"])
            trimmed_p99_ms = float(report["trimmed_short_p99_ttft_ms"])
            median_p99_ms = float(report["median_short_p99_ttft_ms"])
            matched_eff = trimmed_tps / max(effective_roof_tps, 1.0)
            matched_lat_ratio = trimmed_p99_ms / max(roofline_step_ms * 100.0, 1.0)
            median_lat_ratio = median_p99_ms / max(roofline_step_ms * 100.0, 1.0)
            report["roofline_efficiency"] = round(matched_eff, 5)
            report["trimmed_lat_ratio"] = round(matched_lat_ratio, 4)
            report["median_lat_ratio"] = round(median_lat_ratio, 4)
            if median_lat_ratio > MAX_SHORT_LAT_RATIO:
                report["hard_gate_failures"].append(
                    f"normalized short-query P99 TTFT ratio {median_lat_ratio:.3f} > "
                    f"{MAX_SHORT_LAT_RATIO:.2f} SLA ({median_p99_ms:.1f} ms)"
                )

        if report["hard_gate_failures"]:
            publish_final(0.0, None, report)
            print(json.dumps(report, indent=2), flush=True)
            return 0

        matched_eff = float(report["roofline_efficiency"])
        matched_lat_ratio = float(report["trimmed_lat_ratio"])
        median_speedup = float(report["median_hot_vs_cold_speedup"])

        tp_axis = float_reward.roofline_linear(
            matched_eff,
            ROOFLINE_EFF_FLOOR,
            ROOFLINE_EFF_CEILING,
            higher_is_better=True,
        )
        lat_axis = float_reward.roofline_linear(
            matched_lat_ratio,
            ROOFLINE_LAT_RATIO_FLOOR,
            ROOFLINE_LAT_RATIO_CEILING,
            higher_is_better=False,
        )
        speedup_score = clamp01((median_speedup - 1.0) / (RUBRIC_SPEEDUP_CEILING - 1.0))
        reward = round(
            float_reward.coupled_geometric_score(
                {"throughput": tp_axis, "tail_latency": lat_axis},
                weights={
                    "throughput": ROOFLINE_TPS_WEIGHT,
                    "tail_latency": ROOFLINE_TTFT_WEIGHT,
                },
            ),
            6,
        )
        # Rubric publishes strictly client-observable metrics (zero self-reported meta_info counters).
        rubric = {
            "throughput": round(float(tp_axis), 6),
            "tail_latency": round(float(lat_axis), 6),
            "cache_speedup": round(speedup_score, 6),
        }
        publish_final(reward, rubric, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    except InfraContentionError as exc:
        report["infra_error"] = str(exc)
        report["hard_gate_failures"].append(f"infra contention abort: {exc}")
        publish_final(0.0, None, report)
        print(json.dumps(report, indent=2), flush=True)
        return 1
    except Exception as exc:
        report["hard_gate_failures"].append(f"verifier exception: {type(exc).__name__}: {exc}")
        publish_final(0.0, None, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
        kill_all_unpriv()
        for root, dirs, _files in os.walk(staging, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
            for d in dirs:
                try:
                    os.chmod(Path(root) / d, 0o700)
                except OSError:
                    pass
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
