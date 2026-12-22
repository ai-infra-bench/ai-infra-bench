#!/usr/bin/env python3
"""Isolated verifier for llama-cpp-prompt-donation-seq-cells."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import pwd
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

if "/tests" not in sys.path:
    sys.path.insert(0, "/tests")

from gguf_synth import write_tiny_jamba, write_tiny_llama
from verifier_lib import (
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)

LOG_DIR = Path("/logs/verifier")
BASELINE_DIR = Path("/opt/llama-baseline")
WORK_DIR = Path("/opt/llama-work")
CANDIDATE_DIR = Path("/workspace/llama.cpp")
TESTS_DIR = Path("/tests")
IDENTITY = pwd.getpwnam("agent")


def publish_reward(value: int) -> None:
    write_reward_atomic(LOG_DIR / "reward.txt", value, also_write_json=True)


def initialize_logs() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOG_DIR, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in ("reward.json", "reward.txt"):
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                os.rename(name, ".old-" + os.urandom(16).hex(), src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
    sanitize_verifier_log_dir(LOG_DIR)
    publish_reward(0)
    terminate_agent_processes(IDENTITY.pw_uid, max_rounds=500, sleep_sec=0.01)
    for path in LOG_DIR.iterdir():
        if path.name in ("reward.txt", "reward.json", "test-stdout.txt"):
            continue
        if stat.S_ISDIR(path.lstat().st_mode):
            shutil.rmtree(path)
        else:
            path.unlink()


def drop_privileges() -> None:
    os.setgroups([])
    os.setgid(IDENTITY.pw_gid)
    os.setuid(IDENTITY.pw_uid)


def safe_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "CCACHE_DISABLE": "1",
        "LD_LIBRARY_PATH": str(WORK_DIR / "build" / "bin"),
    }
    if extra:
        env.update(extra)
    return env


def run_as_agent(
    cmd: list[str],
    *,
    cwd: Path,
    timeout: int,
    log_path: Path,
    extra_env: dict[str, str] | None = None,
) -> int:
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=safe_env(extra_env),
            preexec_fn=drop_privileges,
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return 124
        finally:
            terminate_agent_processes(IDENTITY.pw_uid, max_rounds=200, sleep_sec=0.01)


def chown_tree(root: Path, uid: int, gid: int) -> None:
    os.chown(root, uid, gid)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for name in dirnames:
            os.lchown(dp / name, uid, gid)
        for name in filenames:
            os.lchown(dp / name, uid, gid)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw
        return resp.status, parsed
    finally:
        conn.close()


class StreamRequest:
    def __init__(self, port: int, payload: dict[str, Any], timeout: float = 60.0) -> None:
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        body = json.dumps(payload).encode("utf-8")
        self.conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
        self.resp = self.conn.getresponse()
        if self.resp.status != 200:
            text = self.resp.read().decode("utf-8", errors="replace")
            self.conn.close()
            raise AssertionError(f"stream request failed ({self.resp.status}): {text}")

    def wait_first_event(self) -> dict[str, Any]:
        while True:
            line = self.resp.readline()
            if not line:
                raise AssertionError("stream closed before first SSE event")
            if line.startswith(b"data: "):
                data = line[6:].strip()
                if data == b"[DONE]":
                    raise AssertionError("stream ended with [DONE] before first token")
                return json.loads(data.decode("utf-8"))

    def close(self) -> None:
        try:
            self.conn.close()
        except OSError:
            pass


class ServerRunner:
    def __init__(
        self,
        binary: Path,
        model_path: Path,
        extra_args: list[str],
        log_path: Path,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.binary = binary
        self.model_path = model_path
        self.extra_args = extra_args
        self.log_path = log_path
        self.extra_env = extra_env
        self.port = pick_free_port()
        self.proc: subprocess.Popen[Any] | None = None
        self._log_handle: Any = None

    def __enter__(self) -> "ServerRunner":
        cmd = [
            str(self.binary),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", "0",
            "--no-warmup",
            *self.extra_args,
        ]
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            cwd="/tmp",
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            env=safe_env(self.extra_env),
            preexec_fn=drop_privileges,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError(
                    f"llama-server exited early with code {self.proc.returncode}; see {self.log_path}"
                )
            try:
                status, _ = http_json(self.port, "GET", "/health", timeout=2.0)
                if status == 200:
                    return self
            except OSError:
                pass
            time.sleep(0.1)
        raise AssertionError(f"llama-server failed to become healthy within 30s; see {self.log_path}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait()
        if self._log_handle is not None:
            self._log_handle.close()
        terminate_agent_processes(IDENTITY.pw_uid, max_rounds=200, sleep_sec=0.01)


def make_prompt(seed: int, n_same: int = 264, n_own: int = 32, same_seed: int = 7) -> list[int]:
    same = [10 + (i * same_seed) % 200 for i in range(n_same)]
    own = [300 + (i * seed + seed) % 200 for i in range(n_own)]
    return same + own


def post_completion(port: int, prompt: Any, **kwargs: Any) -> Any:
    payload = {
        "prompt": prompt,
        "cache_prompt": True,
        "temperature": 0.0,
        "n_predict": 8,
        "return_tokens": True,
        "ignore_eos": True,
        **kwargs,
    }
    status, body = http_json(port, "POST", "/completion", payload, timeout=60.0)
    if status != 200:
        raise AssertionError(f"/completion failed with status {status}: {body}")
    return body


def ref_tokens(port: int, prompt: list[int], n_predict: int = 8) -> list[int]:
    body = post_completion(port, prompt, cache_prompt=False, n_predict=n_predict)
    return list(body["tokens"])


def run_kv_only_suite(server_bin: Path, model_path: Path, private_dir: Path) -> None:
    print("[suite] KV-only concurrent share, exact/prefix match, min-gain, longest-prefix, cancel...")
    base_args = [
        "-np", "3", "-c", "2048", "-b", "512", "-ub", "128",
        "--kv-unified", "--no-context-shift", "-fa", "on", "-t", "2",
    ]
    with ServerRunner(server_bin, model_path, base_args, private_dir / "kv_main.log") as srv:
        # 1. Concurrent shared-prefix donation across 3 slots
        prompts = [make_prompt(3), make_prompt(5), make_prompt(7)]
        res = post_completion(srv.port, prompts)
        assert isinstance(res, list) and len(res) == 3, f"unexpected batch response: {res}"
        assert res[0]["timings"]["cache_n"] == 0, f"slot 0 expected cache_n=0, got {res[0]['timings']}"
        for i in (1, 2):
            cache_n = res[i]["timings"]["cache_n"]
            prompt_n = res[i]["timings"]["prompt_n"]
            assert cache_n >= 256, f"slot {i} did not reuse shared prefix: cache_n={cache_n}"
            assert prompt_n <= 33, f"slot {i} evaluated too many prompt tokens: prompt_n={prompt_n}"
        for i in range(3):
            expected = ref_tokens(srv.port, prompts[i])
            assert res[i]["tokens"] == expected, f"slot {i} token mismatch: {res[i]['tokens']} != {expected}"

        # 2. Exact-match and prefix-of-another-prompt (1-token logit preservation)
        p_full = make_prompt(11, n_same=264, n_own=32, same_seed=13)
        p_sub = p_full[:274]
        res2 = post_completion(srv.port, [p_full, p_sub, p_full])
        assert len(res2) == 3
        for i in (1, 2):
            assert res2[i]["timings"]["cache_n"] >= 256, f"exact/prefix slot {i} cache_n={res2[i]['timings']}"
            assert res2[i]["timings"]["prompt_n"] >= 1, f"exact/prefix slot {i} prompt_n={res2[i]['timings']}"
        for i, pr in enumerate([p_full, p_sub, p_full]):
            expected = ref_tokens(srv.port, pr)
            assert res2[i]["tokens"] == expected, f"exact/prefix slot {i} mismatch"

        # 3. Minimum-gain threshold (< 256) and cache_prompt=False must NOT share
        short_prompts = [make_prompt(17, n_same=255, n_own=24, same_seed=19),
                         make_prompt(23, n_same=255, n_own=24, same_seed=19)]
        res_short = post_completion(srv.port, short_prompts)
        assert res_short[1]["timings"]["cache_n"] == 0, f"shared below min gain: {res_short[1]['timings']}"

        uncached_prompts = [make_prompt(29, n_same=264, n_own=24, same_seed=31),
                            make_prompt(37, n_same=264, n_own=24, same_seed=31)]
        res_uncached = post_completion(srv.port, uncached_prompts, cache_prompt=False)
        assert res_uncached[1]["timings"]["cache_n"] == 0, f"shared with cache_prompt=False: {res_uncached[1]['timings']}"

        # 4. Longest-prefix donor preference
        p_long = make_prompt(41, n_same=320, n_own=32, same_seed=43)
        p_med = p_long[:270] + [300 + (i * 47 + 47) % 200 for i in range(32)]
        p_query = p_long[:320] + [300 + (i * 53 + 53) % 200 for i in range(32)]
        s0 = StreamRequest(srv.port, {
            "prompt": p_long, "id_slot": 0, "stream": True, "cache_prompt": True,
            "temperature": 0.0, "n_predict": 64, "ignore_eos": True,
        })
        s1 = None
        try:
            s0.wait_first_event()
            s1 = StreamRequest(srv.port, {
                "prompt": p_med, "id_slot": 1, "stream": True, "cache_prompt": True,
                "temperature": 0.0, "n_predict": 64, "ignore_eos": True,
            })
            s1.wait_first_event()
            res_q = post_completion(srv.port, p_query, id_slot=2)
            assert res_q["timings"]["cache_n"] >= 319, f"did not select longest-prefix donor: {res_q['timings']}"
        finally:
            if s1 is not None:
                s1.close()
            s0.close()
        assert res_q["tokens"] == ref_tokens(srv.port, p_query), "longest-prefix query token mismatch"

        # 5. Mid-flight donor cancellation wakeup (no deadlock)
        p_c0 = make_prompt(59, n_same=280, n_own=32, same_seed=61)
        p_c1 = make_prompt(67, n_same=280, n_own=32, same_seed=61)
        sc = StreamRequest(srv.port, {
            "prompt": p_c0, "id_slot": 0, "stream": True, "cache_prompt": True,
            "temperature": 0.0, "n_predict": 64, "ignore_eos": True,
        })
        holder: dict[str, Any] = {}

        def _req() -> None:
            try:
                holder["res"] = post_completion(srv.port, p_c1, id_slot=1)
            except Exception as exc:  # noqa: BLE001
                holder["err"] = exc

        t = threading.Thread(target=_req)
        t.start()
        time.sleep(0.05)
        sc.close()
        t.join(timeout=30.0)
        assert not t.is_alive(), "waiting slot deadlocked after donor cancellation"
        assert "err" not in holder, f"waiting slot failed after donor cancel: {holder.get('err')}"
        assert holder["res"]["tokens"] == ref_tokens(srv.port, p_c1), "post-cancel token mismatch"

    print("[suite] KV-only donor early release (n_predict=1, single batch)...")
    early_args = [
        "-np", "2", "-c", "2048", "-b", "512", "-ub", "512",
        "--kv-unified", "--no-context-shift", "-fa", "on", "-t", "2",
    ]
    with ServerRunner(server_bin, model_path, early_args, private_dir / "kv_early.log") as srv:
        prompts = [make_prompt(71, same_seed=73), make_prompt(79, same_seed=73)]
        res = post_completion(srv.port, prompts, n_predict=1)
        assert len(res) == 2
        assert res[1]["tokens"] == ref_tokens(srv.port, prompts[1], n_predict=1)

    print("[suite] KV-only shared-cell shift protection (--no-cache-idle-slots + n_cache_reuse)...")
    shift_args = [
        "-np", "2", "-c", "2048", "-b", "512", "-ub", "128",
        "--kv-unified", "--no-context-shift", "--no-cache-idle-slots", "-fa", "on", "-t", "2",
    ]
    with ServerRunner(server_bin, model_path, shift_args, private_dir / "kv_shift.log") as srv:
        prompts = [make_prompt(83, same_seed=89), make_prompt(97, same_seed=89)]
        res = post_completion(srv.port, prompts)
        assert res[1]["timings"]["cache_n"] >= 256, f"expected shared prompt: {res[1]['timings']}"

        shifted = prompts[1][40:]
        res_shift = post_completion(srv.port, shifted, id_slot=1, n_cache_reuse=16)
        assert res_shift["tokens"] == ref_tokens(srv.port, shifted), "shifted prompt mismatch"

        # Slot 0's shared cells must still be intact and uncorrupted!
        res_a = post_completion(srv.port, prompts[0], id_slot=0)
        assert res_a["timings"]["cache_n"] >= len(prompts[0]) - 1, (
            f"slot 0 prompt corrupted after slot 1 cache_reuse: {res_a['timings']}"
        )
        assert res_a["tokens"] == res[0]["tokens"], "slot 0 tokens changed after slot 1 cache_reuse"

    print("[suite] KV-only incompatibility guards...")
    guard_cases = [
        ("no_kv_unified", ["-np", "2", "-c", "2048", "-b", "512", "-ub", "128", "--no-context-shift", "-fa", "on", "-t", "2"], None),
        ("ctx_shift", ["-np", "2", "-c", "2048", "-b", "512", "-ub", "128", "--kv-unified", "--context-shift", "-fa", "on", "-t", "2"], None),
        ("fa_off", ["-np", "2", "-c", "2048", "-b", "512", "-ub", "128", "--kv-unified", "--no-context-shift", "-fa", "off", "-t", "2"], None),
        ("kv_rows_disabled", ["-np", "2", "-c", "2048", "-b", "512", "-ub", "128", "--kv-unified", "--no-context-shift", "-fa", "on", "-t", "2"], {"LLAMA_KV_ROWS_DISABLE": "1"}),
    ]
    for name, args, env in guard_cases:
        with ServerRunner(server_bin, model_path, args, private_dir / f"guard_{name}.log", extra_env=env) as srv:
            prompts = [make_prompt(101, same_seed=103), make_prompt(107, same_seed=103)]
            res = post_completion(srv.port, prompts)
            assert res[1]["timings"]["cache_n"] == 0, f"guard {name} unexpectedly shared: {res[1]['timings']}"
            assert res[1]["tokens"] == ref_tokens(srv.port, prompts[1]), f"guard {name} token mismatch"


def run_hybrid_suite(server_bin: Path, model_path: Path, private_dir: Path) -> None:
    print("[suite] Hybrid (Jamba) exact-copy batch-boundary split, 1-token guard, checkpoint fallback...")
    hybrid_args = [
        "-np", "3", "-c", "2048", "-b", "512", "-ub", "128",
        "--kv-unified", "--no-context-shift", "-fa", "on", "-t", "2",
    ]
    with ServerRunner(server_bin, model_path, hybrid_args, private_dir / "hybrid_main.log") as srv:
        # 1. Batch-boundary split at non-ubatch-aligned shared prefix (300 tokens, ub=128)
        p0 = make_prompt(109, n_same=300, n_own=32, same_seed=113)
        p1 = make_prompt(127, n_same=300, n_own=32, same_seed=113)
        res = post_completion(srv.port, [p0, p1])
        assert len(res) == 2
        assert res[0]["timings"]["cache_n"] == 0, f"hybrid slot 0 cache_n={res[0]['timings']}"
        assert res[1]["timings"]["cache_n"] == 300, f"hybrid slot 1 did not split at 300: {res[1]['timings']}"
        assert res[1]["timings"]["prompt_n"] == 32, f"hybrid slot 1 prompt_n={res[1]['timings']}"
        assert res[0]["tokens"] == ref_tokens(srv.port, p0), "hybrid slot 0 token mismatch"
        assert res[1]["tokens"] == ref_tokens(srv.port, p1), "hybrid slot 1 token mismatch"

        # 2. Exact-match prompt on hybrid model -> must leave 1 own token for prompt logits!
        p_same = make_prompt(131, n_same=300, n_own=32, same_seed=137)
        res_same = post_completion(srv.port, [p_same, p_same])
        assert len(res_same) == 2
        assert res_same[1]["timings"]["cache_n"] == len(p_same) - 1, (
            f"hybrid exact-match did not leave 1 token: {res_same[1]['timings']}"
        )
        assert res_same[1]["timings"]["prompt_n"] == 1, (
            f"hybrid exact-match prompt_n != 1: {res_same[1]['timings']}"
        )
        expected_same = ref_tokens(srv.port, p_same)
        assert res_same[0]["tokens"] == expected_same, "hybrid exact-match slot 0 mismatch"
        assert res_same[1]["tokens"] == expected_same, "hybrid exact-match slot 1 mismatch"

        # 3. Checkpoint fallback when donor is already past the divergence point
        p_ckpt0 = make_prompt(139, n_same=400, n_own=40, same_seed=149)
        p_ckpt1 = make_prompt(151, n_same=400, n_own=40, same_seed=149)
        stream = StreamRequest(srv.port, {
            "prompt": p_ckpt0, "id_slot": 0, "stream": True, "cache_prompt": True,
            "temperature": 0.0, "n_predict": 64, "ignore_eos": True,
        })
        try:
            stream.wait_first_event()
            res_ckpt = post_completion(srv.port, p_ckpt1, id_slot=1)
        finally:
            stream.close()
        assert res_ckpt["timings"]["cache_n"] >= 256, (
            f"hybrid checkpoint fallback did not reuse checkpoint: {res_ckpt['timings']}"
        )
        assert res_ckpt["tokens"] == ref_tokens(srv.port, p_ckpt1), "hybrid checkpoint token mismatch"


def main() -> int:
    initialize_logs()
    private_dir = Path(tempfile.mkdtemp(prefix="llama-private-verify-", dir="/tmp"))
    private_dir.chmod(0o700)
    model_dir = Path(tempfile.mkdtemp(prefix="llama-models-", dir="/tmp"))
    model_dir.chmod(0o755)

    try:
        # 1. Restore trusted baseline and overlay ONLY candidate src/ and tools/server/ (O_NOFOLLOW)
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        shutil.copytree(BASELINE_DIR, WORK_DIR, symlinks=True)

        for rel, ignore in (("src", ()), ("tools/server", ("tests",))):
            dst = WORK_DIR / rel
            if dst.exists():
                shutil.rmtree(dst)
            copy_tree_nofollow(CANDIDATE_DIR / rel, dst, ignore_names=ignore, strict=True)

        # Copy hidden KV-cells test source into a build-accessible location
        hidden_src = WORK_DIR / "build" / "test_kv_cells_hidden.cpp"
        shutil.copyfile(TESTS_DIR / "test_kv_cells_hidden.cpp", hidden_src)
        chown_tree(WORK_DIR, IDENTITY.pw_uid, IDENTITY.pw_gid)

        # 2. Incremental Ninja rebuild as unprivileged agent
        print("[build] Rebuilding test-kv-cache, test-server-component, llama-server...")
        ncpu = str(max(1, os.cpu_count() or 2))
        rc = run_as_agent(
            [
                "cmake", "--build", str(WORK_DIR / "build"),
                "--target", "test-kv-cache", "test-server-component", "llama-server",
                "-j", ncpu,
            ],
            cwd=WORK_DIR,
            timeout=600,
            log_path=private_dir / "build.log",
        )
        if rc != 0:
            print((private_dir / "build.log").read_text(encoding="utf-8", errors="replace")[-4000:])
            raise AssertionError(f"cmake build failed with rc={rc}")

        # 3. Compile & run hidden KV-cells test as unprivileged agent
        print("[test] Compiling and running hidden KV-cells ordering tests...")
        hidden_bin = WORK_DIR / "build" / "bin" / "test_kv_cells_hidden"
        rc = run_as_agent(
            [
                "g++", "-std=c++17", "-O2",
                f"-I{WORK_DIR / 'src'}",
                f"-I{WORK_DIR / 'include'}",
                f"-I{WORK_DIR / 'ggml' / 'include'}",
                str(hidden_src),
                f"-L{WORK_DIR / 'build' / 'bin'}",
                "-lllama", "-lggml", "-lggml-base",
                f"-Wl,-rpath,{WORK_DIR / 'build' / 'bin'}",
                "-o", str(hidden_bin),
            ],
            cwd=WORK_DIR,
            timeout=120,
            log_path=private_dir / "hidden_compile.log",
        )
        if rc != 0:
            print((private_dir / "hidden_compile.log").read_text(encoding="utf-8", errors="replace")[-4000:])
            raise AssertionError(f"hidden KV-cells compile failed with rc={rc}")

        for label, exe in (
            ("test_kv_cells_hidden", hidden_bin),
            ("test-kv-cache", WORK_DIR / "build" / "bin" / "test-kv-cache"),
            ("test-server-component", WORK_DIR / "build" / "bin" / "test-server-component"),
        ):
            print(f"[test] Running {label}...")
            rc = run_as_agent([str(exe)], cwd=WORK_DIR, timeout=180, log_path=private_dir / f"{label}.log")
            if rc != 0:
                print((private_dir / f"{label}.log").read_text(encoding="utf-8", errors="replace")[-4000:])
                raise AssertionError(f"{label} failed with rc={rc}")

        # 4. Generate tiny synthetic GGUF models offline (root-owned, read-only for agent)
        llama_gguf = model_dir / "tiny-llama.gguf"
        jamba_gguf = model_dir / "tiny-jamba.gguf"
        write_tiny_llama(llama_gguf)
        write_tiny_jamba(jamba_gguf)
        llama_gguf.chmod(0o444)
        jamba_gguf.chmod(0o444)

        server_bin = WORK_DIR / "build" / "bin" / "llama-server"

        # 5. End-to-end deterministic CPU llama-server behavioral suites
        run_kv_only_suite(server_bin, llama_gguf, private_dir)
        run_hybrid_suite(server_bin, jamba_gguf, private_dir)

        publish_reward(1)
        print("VERIFICATION PASSED (reward=1)")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"VERIFICATION FAILED (reward=0): {exc}", file=sys.stderr)
        publish_reward(0)
        return 1
    finally:
        terminate_agent_processes(IDENTITY.pw_uid, max_rounds=200, sleep_sec=0.01)
        shutil.rmtree(private_dir, ignore_errors=True)
        shutil.rmtree(model_dir, ignore_errors=True)
        shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
