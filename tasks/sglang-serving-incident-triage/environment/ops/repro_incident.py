#!/usr/bin/env python3
"""Local incident reproducer exercising disconnect soak, prefix-cache scan resistance, and mixed load."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time
import httpx
import psutil


def make_hot_prefixes(seed: int, count: int = 8, length: int = 650) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i:04d}" for i in range(80, 1200)]
    return [
        " ".join(["system", "service", "context", "prefix"] + [rng.choice(vocab) for _ in range(length)])
        for _ in range(count)
    ]


def make_cold_docs(seed: int, count: int, length: int = 1400) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i:04d}" for i in range(1200, 2800)]
    return [
        " ".join(["document", "analysis"] + [rng.choice(vocab) for _ in range(length)])
        for _ in range(count)
    ]


def make_short_queries(hot_prefixes: list[str], seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i:04d}" for i in range(2800, 3600)]
    return [
        hot_prefixes[i % len(hot_prefixes)]
        + " "
        + " ".join(["user", "request"] + [rng.choice(vocab) for _ in range(16)])
        for i in range(count)
    ]


def make_cold_controls(seed: int, count: int, length: int = 666) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i:04d}" for i in range(1200, 2800)]
    return [
        " ".join(["cold", "control", "context", "prefix"] + [rng.choice(vocab) for _ in range(length)])
        for _ in range(count)
    ]


def make_abort_prompts(seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i:04d}" for i in range(150, 1600)]
    return [
        " ".join(["stream", "client", "cancel"] + [rng.choice(vocab) for _ in range(220)])
        for _ in range(count)
    ]


def tree_rss_mb(root_pid: int) -> float:
    try:
        parent = psutil.Process(root_pid)
        procs = [parent] + parent.children(recursive=True)
    except psutil.Error:
        return 0.0
    total = 0
    for proc in procs:
        try:
            total += proc.memory_info().rss
        except psutil.Error:
            pass
    return total / (1024 * 1024)


async def stream_request(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    max_new_tokens: int,
    abort_after_chunks: int | None = None,
    timeout: float = 60.0,
) -> dict:
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    seen_ids: list[int] = []
    last_ids: list[int] = []
    last_meta: dict = {}
    try:
        async with client.stream("POST", f"{base_url}/generate", json=payload, timeout=timeout) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                oids = obj.get("output_ids")
                if isinstance(oids, list) and len(oids) > 0:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    seen_ids.extend(int(x) for x in oids)
                    last_ids = [int(x) for x in oids]
                chunks += 1
                if isinstance(obj.get("meta_info"), dict):
                    last_meta = obj["meta_info"]
                if abort_after_chunks is not None and chunks >= abort_after_chunks:
                    return {"aborted": True, "chunks": chunks}
    except httpx.HTTPError as exc:
        return {"error": str(exc)}
    elapsed = time.perf_counter() - t0
    tok_count = len(last_ids) if len(last_ids) == max_new_tokens else len(seen_ids)
    return {
        "aborted": False,
        "ttft_ms": (ttft if ttft is not None else elapsed) * 1000.0,
        "client_tokens": tok_count,
        "prompt_tokens": int(last_meta.get("prompt_tokens", 0)),
        "cached_tokens": int(last_meta.get("cached_tokens", 0)),
    }


async def run_workload(base_url: str, root_pid: int | None, waves: int, rounds: int) -> dict:
    hot_prefixes = make_hot_prefixes(101, count=8, length=650)
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits) as client:
        # 1. Warmup + disconnect soak waves
        warmup_qs = make_short_queries(hot_prefixes, 102, 8)
        await asyncio.gather(*[stream_request(client, base_url, p, 16) for p in warmup_qs])

        rss_series: list[float] = []
        soak_errors = 0
        for wave in range(waves):
            aborts = make_abort_prompts(200 + wave, 20)
            res = await asyncio.gather(
                *[stream_request(client, base_url, p, 2048, abort_after_chunks=2, timeout=30.0) for p in aborts]
            )
            soak_errors += sum(1 for r in res if "error" in r)
            await asyncio.sleep(2.0)
            if root_pid:
                rss_series.append(round(tree_rss_mb(root_pid), 1))

        # 2. Observable hot-prefix vs cold-control scan-resistance probe
        cold_ctrl_ttfts: list[float] = []
        for idx in range(3):
            cqs = make_cold_controls(250 + idx, 8, length=666)
            cp = await asyncio.gather(*[stream_request(client, base_url, p, 8) for p in cqs])
            if idx >= 1:
                cold_ctrl_ttfts.append(statistics.median(x["ttft_ms"] for x in cp if "ttft_ms" in x))
        cold_med_ms = statistics.median(cold_ctrl_ttfts) if cold_ctrl_ttfts else 0.0

        for pw in range(3):
            wqs = make_short_queries(hot_prefixes, 300 + pw, 8)
            for j in range(0, 8, 2):
                await asyncio.gather(*[stream_request(client, base_url, p, 4) for p in wqs[j : j + 2]])

        scan_docs = make_cold_docs(350, 7, length=1500)
        for doc in scan_docs:
            await stream_request(client, base_url, doc, 4)
        hot_probe = await asyncio.gather(
            *[stream_request(client, base_url, p, 8) for p in make_short_queries(hot_prefixes, 360, 8)]
        )
        hot_med_ms = statistics.median(x["ttft_ms"] for x in hot_probe if "ttft_ms" in x)
        hot_hit_rate = sum(x.get("cached_tokens", 0) for x in hot_probe) / max(
            sum(x.get("prompt_tokens", 0) for x in hot_probe), 1
        )

        # 3. Mixed high-concurrency workload
        mixed_hot = hot_prefixes[:4]
        tps_rounds: list[float] = []
        p99_rounds: list[float] = []
        perf_errors = 0
        for r_idx in range(rounds):
            cold_docs = make_cold_docs(400 + r_idx, 4, length=1400)
            short_qs = make_short_queries(mixed_hot, 500 + r_idx, 96)
            t0 = time.perf_counter()
            short_ttfts: list[float] = []
            total_gen = 0
            for sw in range(2):
                c_slice = cold_docs[sw * 2 : (sw + 1) * 2]
                s_slice = short_qs[sw * 48 : (sw + 1) * 48]
                mixed = await asyncio.gather(
                    *[stream_request(client, base_url, p, 16) for p in c_slice],
                    *[stream_request(client, base_url, p, 64) for p in s_slice],
                )
                for item in mixed[:2]:
                    if "error" in item:
                        perf_errors += 1
                    else:
                        total_gen += item["client_tokens"]
                for item in mixed[2:]:
                    if "error" in item:
                        perf_errors += 1
                    else:
                        total_gen += item["client_tokens"]
                        short_ttfts.append(item["ttft_ms"])
            wall = time.perf_counter() - t0
            short_ttfts.sort()
            p99 = short_ttfts[min(len(short_ttfts) - 1, int(0.99 * len(short_ttfts)))] if short_ttfts else 99999.0
            tps_rounds.append(total_gen / max(wall, 1e-6))
            p99_rounds.append(p99)

        rss_delta = round(rss_series[-1] - rss_series[0], 1) if len(rss_series) >= 2 else 0.0
        return {
            "soak_errors": soak_errors,
            "perf_errors": perf_errors,
            "rss_mb_series": rss_series,
            "rss_delta_mb": rss_delta,
            "scan_hot_ttft_ms": round(hot_med_ms, 2),
            "scan_cold_ttft_ms": round(cold_med_ms, 2),
            "scan_cold_over_hot_ratio": round(cold_med_ms / max(hot_med_ms, 0.1), 2),
            "scan_hot_cache_hit_rate": round(hot_hit_rate, 4),
            "median_gen_tokens_per_sec": round(statistics.median(tps_rounds), 2) if tps_rounds else 0.0,
            "median_short_p99_ttft_ms": round(statistics.median(p99_rounds), 2) if p99_rounds else 0.0,
        }


def wait_ready(base_url: str, proc: subprocess.Popen, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for server /health")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce production serving incident locally.")
    parser.add_argument("--url", default=None, help="Existing server URL; launches local server if omitted.")
    parser.add_argument("--port", type=int, default=30010)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    proc = None
    try:
        if args.url:
            base_url = args.url.rstrip("/")
            root_pid = None
        else:
            base_url = f"http://127.0.0.1:{args.port}"
            launcher = Path(__file__).resolve().parent / "launch_server.py"
            proc = subprocess.Popen(
                [sys.executable, str(launcher), "--host", "127.0.0.1", "--port", str(args.port)],
                start_new_session=True,
            )
            root_pid = proc.pid
            wait_ready(base_url, proc)
        report = asyncio.run(run_workload(base_url, root_pid, args.waves, args.rounds))
        print(json.dumps(report, indent=2))
    finally:
        if proc is not None and proc.poll() is None:
            t_stop = time.perf_counter()
            try:
                os.kill(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
                print(f"[repro] SIGTERM clean exit in {time.perf_counter() - t_stop:.2f}s", file=sys.stderr)
            except Exception:
                print("[repro] SIGTERM timed out; sending SIGKILL", file=sys.stderr)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass


if __name__ == "__main__":
    main()
