#!/usr/bin/env python3
"""Isolated verifier for llama-cpp-kv-exhaustion-preemption."""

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

from gguf_synth import write_tiny_llama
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


def http_request(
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

    def read_event(self) -> dict[str, Any] | None:
        while True:
            line = self.resp.readline()
            if not line:
                return None
            if line.startswith(b"data: "):
                data = line[6:].strip()
                if data == b"[DONE]":
                    return None
                return json.loads(data.decode("utf-8"))

    def read_all(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while True:
            ev = self.read_event()
            if ev is None:
                break
            events.append(ev)
        return events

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
                status, _ = http_request(self.port, "GET", "/health", timeout=2.0)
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


def make_prompt(seed: int, length: int = 24) -> list[int]:
    return [10 + ((i * (seed + 3) + seed * 17) % 400) for i in range(length)]


def get_metrics(port: int) -> dict[str, float]:
    status, body = http_request(port, "GET", "/metrics", timeout=15.0)
    assert status == 200 and isinstance(body, str), f"/metrics failed: status={status} body={body!r}"
    out: dict[str, float] = {}
    for line in body.splitlines():
        for name in (
            "kv_preemptions_total",
            "kv_preempted_tokens_total",
            "prompt_tokens_total",
        ):
            prefix = f"llamacpp:{name} "
            if line.startswith(prefix):
                out[name] = float(line[len(prefix):].strip())
    for name in ("kv_preemptions_total", "kv_preempted_tokens_total", "prompt_tokens_total"):
        assert name in out, f"missing metric llamacpp:{name} in /metrics output"
    return out


def post_completion(port: int, prompt: Any, n_predict: int, **kwargs: Any) -> tuple[int, Any]:
    payload = {
        "prompt": prompt,
        "cache_prompt": False,
        "temperature": 0.0,
        "n_predict": n_predict,
        "return_tokens": True,
        "ignore_eos": True,
        **kwargs,
    }
    return http_request(port, "POST", "/completion", payload, timeout=120.0)


def solo_reference(port: int, prompt: list[int], n_predict: int) -> dict[str, Any]:
    status, body = post_completion(port, prompt, n_predict)
    assert status == 200 and isinstance(body, dict), f"solo reference failed ({status}): {body}"
    assert body["timings"]["predicted_n"] == n_predict, f"solo predicted_n mismatch: {body['timings']}"
    return body


def has_error_payload(status: int, body: Any) -> bool:
    if status != 200:
        return True
    if isinstance(body, dict) and "error" in body:
        return True
    if isinstance(body, list) and any(isinstance(item, dict) and "error" in item for item in body):
        return True
    return False


def run_preempt_e2e_suite(server_bin: Path, model_path: Path, private_dir: Path) -> None:
    base_args = [
        "-np", "4", "-c", "256", "-b", "512", "-ub", "128",
        "--kv-unified", "--no-context-shift", "--metrics", "-t", "2",
    ]

    print("[suite] 1. Overflow batch completion, exact greedy parity, timings & metrics...")
    with ServerRunner(server_bin, model_path, base_args, private_dir / "preempt_main.log") as srv:
        prompts = [make_prompt(i, length=24) for i in range(4)]
        refs = [solo_reference(srv.port, p, 64) for p in prompts]
        m_before = get_metrics(srv.port)
        assert m_before["kv_preemptions_total"] == 0, f"unexpected solo preemption: {m_before}"
        assert m_before["kv_preempted_tokens_total"] == 0, f"unexpected solo preempted tokens: {m_before}"

        # 4 * (24 + 64) = 352 > 256, each solo = 88 < 256
        status, body = post_completion(srv.port, prompts, 64)
        assert status == 200 and isinstance(body, list) and len(body) == 4, (
            f"overflow batch failed ({status}): {body}"
        )
        m_after = get_metrics(srv.port)
        assert m_after["kv_preemptions_total"] > 0, f"expected preemption under overflow: {m_after}"
        assert m_after["kv_preempted_tokens_total"] > 0, f"expected preempted tokens > 0: {m_after}"

        expected_prompt_delta = 0
        for i, (res, ref) in enumerate(zip(body, refs)):
            assert "error" not in res, f"slot {i} error: {res}"
            assert res["timings"]["predicted_n"] == 64, f"slot {i} predicted_n: {res['timings']}"
            assert res["timings"]["prompt_n"] == res["tokens_evaluated"], (
                f"slot {i} recomputed tokens leaked into prompt_n: {res['timings']} vs {res['tokens_evaluated']}"
            )
            assert res["tokens"] == ref["tokens"], f"slot {i} greedy token mismatch after preemption"
            assert res["content"] == ref["content"], f"slot {i} content mismatch after preemption"
            expected_prompt_delta += int(res["tokens_evaluated"])

        actual_prompt_delta = m_after["prompt_tokens_total"] - m_before["prompt_tokens_total"]
        assert actual_prompt_delta == expected_prompt_delta, (
            f"prompt_tokens_total double-counted recompute: delta={actual_prompt_delta} != {expected_prompt_delta}"
        )

        # Second overflow batch with asymmetric prompt lengths: (16+32+48+24) + 4*72 = 408 > 256
        asym_lens = [16, 32, 48, 24]
        asym_prompts = [make_prompt(10 + i, length=ln) for i, ln in enumerate(asym_lens)]
        asym_refs = [solo_reference(srv.port, p, 72) for p in asym_prompts]
        m2_before = get_metrics(srv.port)
        status, asym_body = post_completion(srv.port, asym_prompts, 72)
        assert status == 200 and isinstance(asym_body, list) and len(asym_body) == 4, (
            f"second overflow batch failed ({status}): {asym_body}"
        )
        m2_after = get_metrics(srv.port)
        assert m2_after["kv_preemptions_total"] > m2_before["kv_preemptions_total"], (
            f"expected additional preemption in second batch: {m2_before} -> {m2_after}"
        )
        for i, (res, ref) in enumerate(zip(asym_body, asym_refs)):
            assert "error" not in res, f"batch2 slot {i} error: {res}"
            assert res["timings"]["predicted_n"] == 72, f"batch2 slot {i} predicted_n mismatch"
            assert res["timings"]["prompt_n"] == res["tokens_evaluated"], (
                f"batch2 slot {i} prompt_n mismatch"
            )
            assert res["tokens"] == ref["tokens"], f"batch2 slot {i} token mismatch"
            assert res["content"] == ref["content"], f"batch2 slot {i} content mismatch"

    print("[suite] 2. No-pressure control...")
    with ServerRunner(server_bin, model_path, base_args, private_dir / "no_pressure.log") as srv:
        prompts = [make_prompt(20 + i, length=8) for i in range(4)]
        refs = [solo_reference(srv.port, p, 16) for p in prompts]
        status, body = post_completion(srv.port, prompts, 16)
        assert status == 200 and isinstance(body, list) and len(body) == 4
        for i, (res, ref) in enumerate(zip(body, refs)):
            assert res["timings"]["predicted_n"] == 16
            assert res["tokens"] == ref["tokens"], f"no-pressure slot {i} token mismatch"
        m = get_metrics(srv.port)
        assert m["kv_preemptions_total"] == 0, f"no-pressure unexpected preemption: {m}"
        assert m["kv_preempted_tokens_total"] == 0, f"no-pressure unexpected preempted tokens: {m}"

    print("[suite] 3. Streaming completion under preemption (zero errors, exact content parity)...")
    stream_args = [
        "-np", "4", "-c", "192", "-b", "64", "-ub", "64",
        "--kv-unified", "--no-context-shift", "--metrics", "-t", "2",
    ]
    with ServerRunner(server_bin, model_path, stream_args, private_dir / "preempt_stream.log") as srv:
        prompts = [make_prompt(30 + i, length=16) for i in range(4)]
        refs = [solo_reference(srv.port, p, 96) for p in prompts]

        results: list[list[dict[str, Any]] | None] = [None] * 4
        errors: list[Exception | None] = [None] * 4
        barrier = threading.Barrier(4)

        def _stream(idx: int) -> None:
            sr: StreamRequest | None = None
            try:
                barrier.wait(timeout=15.0)
                sr = StreamRequest(srv.port, {
                    "prompt": prompts[idx],
                    "cache_prompt": False,
                    "temperature": 0.0,
                    "n_predict": 96,
                    "stream": True,
                    "ignore_eos": True,
                }, timeout=120.0)
                results[idx] = sr.read_all()
            except Exception as exc:  # noqa: BLE001
                errors[idx] = exc
            finally:
                if sr is not None:
                    sr.close()

        threads = [threading.Thread(target=_stream, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120.0)
            assert not t.is_alive(), "streaming request hung under preemption"
        for i, err in enumerate(errors):
            assert err is None, f"stream {i} raised: {err}"
        for i, (chunks, ref) in enumerate(zip(results, refs)):
            assert chunks and len(chunks) > 0, f"stream {i} returned empty chunks"
            assert all("error" not in c for c in chunks), f"stream {i} emitted error chunk: {chunks}"
            assert chunks[-1].get("stop") is True, f"stream {i} did not terminate with stop=true"
            assert chunks[-1]["timings"]["predicted_n"] == 96, (
                f"stream {i} predicted_n mismatch: {chunks[-1]['timings']}"
            )
            content = "".join(c.get("content", "") for c in chunks)
            assert content == ref["content"], (
                f"stream {i} content mismatch (possible dropped/duplicate token during recompute)"
            )
        m_stream = get_metrics(srv.port)
        assert m_stream["kv_preemptions_total"] > 0, f"streaming test did not trigger preemption: {m_stream}"

    print("[suite] 4. Non-preemptable parent/child group (n_cmpl=2) alongside pausable request...")
    with ServerRunner(server_bin, model_path, base_args, private_dir / "preempt_group.log") as srv:
        p_group = make_prompt(40, length=24)
        p_single = make_prompt(41, length=24)
        ref_single = solo_reference(srv.port, p_single, 72)

        for it in range(3):
            group_sr = StreamRequest(srv.port, {
                "prompt": p_group,
                "n_cmpl": 2,
                "n_predict": 96,
                "stream": True,
                "cache_prompt": False,
                "temperature": 0.0,
                "ignore_eos": True,
            }, timeout=120.0)
            group_events: list[dict[str, Any]] = []
            single_holder: dict[str, Any] = {}

            def _drain_group() -> None:
                try:
                    group_events.extend(group_sr.read_all())
                except Exception as exc:  # noqa: BLE001
                    single_holder["group_err"] = exc
                finally:
                    group_sr.close()

            def _run_single() -> None:
                try:
                    st, bd = post_completion(srv.port, p_single, 72)
                    single_holder["res"] = (st, bd)
                except Exception as exc:  # noqa: BLE001
                    single_holder["single_err"] = exc

            try:
                first_ev = group_sr.read_event()
                assert first_ev is not None and "error" not in first_ev, f"group iter {it} first event bad: {first_ev}"
                group_events.append(first_ev)
                t_g = threading.Thread(target=_drain_group)
                t_s = threading.Thread(target=_run_single)
                t_g.start()
                t_s.start()
                t_g.join(timeout=120.0)
                t_s.join(timeout=120.0)
                assert not t_g.is_alive() and not t_s.is_alive(), f"group iter {it} hung"
            finally:
                group_sr.close()

            assert "group_err" not in single_holder, f"group iter {it} err: {single_holder['group_err']}"
            assert "single_err" not in single_holder, f"single iter {it} err: {single_holder['single_err']}"
            assert all("error" not in ev for ev in group_events), f"group iter {it} emitted error"
            st, bd = single_holder["res"]
            assert st == 200 and isinstance(bd, dict) and "error" not in bd, f"single iter {it} failed: {st} {bd}"
            assert bd["timings"]["predicted_n"] == 72, f"single iter {it} predicted_n mismatch"
            assert bd["tokens"] == ref_single["tokens"], f"single iter {it} token mismatch"

    print("[suite] 5. Disabled CLI flag (--no-kv-unified-preempt) and env var (LLAMA_ARG_KV_UNIFIED_PREEMPT=0)...")
    for label, extra_args, extra_env in (
        ("flag_off", [*base_args, "--no-kv-unified-preempt"], None),
        ("env_off", base_args, {"LLAMA_ARG_KV_UNIFIED_PREEMPT": "0"}),
    ):
        with ServerRunner(server_bin, model_path, extra_args, private_dir / f"{label}.log", extra_env=extra_env) as srv:
            prompts = [make_prompt(50 + i, length=24) for i in range(4)]
            status, body = post_completion(srv.port, prompts, 64)
            assert has_error_payload(status, body), (
                f"{label}: expected failure on KV exhaustion with preemption disabled, got status={status} body={body!r}"
            )
            m = get_metrics(srv.port)
            assert m["kv_preemptions_total"] == 0, f"{label}: expected 0 preemptions, got {m}"
            assert m["kv_preempted_tokens_total"] == 0, f"{label}: expected 0 preempted tokens, got {m}"


def main() -> int:
    initialize_logs()
    private_dir = Path(tempfile.mkdtemp(prefix="llama-private-verify-", dir="/tmp"))
    private_dir.chmod(0o700)
    model_dir = Path(tempfile.mkdtemp(prefix="llama-models-", dir="/tmp"))
    model_dir.chmod(0o755)

    try:
        # 1. Restore trusted baseline and overlay ONLY candidate common/, src/, and tools/server/ (O_NOFOLLOW)
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        shutil.copytree(BASELINE_DIR, WORK_DIR, symlinks=True)

        for rel, ignore in (
            ("common", ()),
            ("src", ()),
            ("tools/server", ("tests",)),
        ):
            dst = WORK_DIR / rel
            if dst.exists():
                shutil.rmtree(dst)
            copy_tree_nofollow(CANDIDATE_DIR / rel, dst, ignore_names=ignore, strict=True)

        chown_tree(WORK_DIR, IDENTITY.pw_uid, IDENTITY.pw_gid)

        # 2. Incremental Ninja rebuild as unprivileged agent
        print("[build] Rebuilding test-server-component and llama-server...")
        ncpu = str(max(1, os.cpu_count() or 2))
        rc = run_as_agent(
            [
                "cmake", "--build", str(WORK_DIR / "build"),
                "--target", "test-server-component", "llama-server",
                "-j", ncpu,
            ],
            cwd=WORK_DIR,
            timeout=600,
            log_path=private_dir / "build.log",
        )
        if rc != 0:
            print((private_dir / "build.log").read_text(encoding="utf-8", errors="replace")[-4000:])
            raise AssertionError(f"cmake build failed with rc={rc}")

        # 3. Run baseline server component unit tests
        print("[test] Running baseline test-server-component...")
        rc = run_as_agent(
            [str(WORK_DIR / "build" / "bin" / "test-server-component")],
            cwd=WORK_DIR,
            timeout=180,
            log_path=private_dir / "test-server-component.log",
        )
        if rc != 0:
            print((private_dir / "test-server-component.log").read_text(encoding="utf-8", errors="replace")[-4000:])
            raise AssertionError(f"test-server-component failed with rc={rc}")

        # 4. Build & run hidden C++ unit harness reusing the exact test-server-component target
        print("[test] Compiling and running hidden KV-preempt component harness...")
        target_cpp = WORK_DIR / "tests" / "test-server-component.cpp"
        shutil.copyfile(TESTS_DIR / "test_kv_preempt_hidden.cpp", target_cpp)
        os.chown(target_cpp, IDENTITY.pw_uid, IDENTITY.pw_gid)
        rc = run_as_agent(
            [
                "cmake", "--build", str(WORK_DIR / "build"),
                "--target", "test-server-component",
                "-j", ncpu,
            ],
            cwd=WORK_DIR,
            timeout=180,
            log_path=private_dir / "hidden_build.log",
        )
        if rc != 0:
            print((private_dir / "hidden_build.log").read_text(encoding="utf-8", errors="replace")[-4000:])
            raise AssertionError(f"hidden component harness build failed with rc={rc}")

        rc = run_as_agent(
            [str(WORK_DIR / "build" / "bin" / "test-server-component")],
            cwd=WORK_DIR,
            timeout=180,
            log_path=private_dir / "test_kv_preempt_hidden.log",
        )
        if rc != 0:
            print((private_dir / "test_kv_preempt_hidden.log").read_text(encoding="utf-8", errors="replace")[-4000:])
            raise AssertionError(f"test_kv_preempt_hidden failed with rc={rc}")

        # 5. Generate tiny synthetic Llama GGUF offline (root-owned, read-only for agent)
        llama_gguf = model_dir / "tiny-llama.gguf"
        write_tiny_llama(llama_gguf)
        llama_gguf.chmod(0o444)

        server_bin = WORK_DIR / "build" / "bin" / "llama-server"

        # 6. End-to-end deterministic CPU llama-server preemption suites
        run_preempt_e2e_suite(server_bin, llama_gguf, private_dir)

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
