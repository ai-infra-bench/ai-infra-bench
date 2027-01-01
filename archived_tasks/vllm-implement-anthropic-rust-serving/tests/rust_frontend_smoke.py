"""Lightweight startup smoke test through VLLM_USE_RUST_FRONTEND=1.

Launches `vllm serve` as the unprivileged `agent` user pointing
`VLLM_RUST_FRONTEND_PATH` at the freshly compiled staged `vllm-rs` binary,
confirms the Rust frontend process was dispatched, and checks `/health`,
`/v1/models`, and a single-token `/v1/chat/completions` request.
"""

from __future__ import annotations

import json
import os
import pwd
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


MODEL_ASSETS = Path("/opt/models/qwen-template")
MODEL_NAME = "local-model"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def read_log(log_path: Path) -> str:
    try:
        fd = os.open(log_path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return ""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise RuntimeError(f"unsupported smoke log entry: {log_path}")
    with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as stream:
        return stream.read()


def wait_ready(port: int, process: subprocess.Popen[str], log_path: Path) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(
                f"vllm serve with VLLM_USE_RUST_FRONTEND=1 exited early "
                f"(rc={process.returncode}):\n{read_log(log_path)}"
            )
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=2
            ) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise AssertionError(
        f"Rust frontend did not become ready:\n{read_log(log_path)}"
    )


def write_dummy_model(path: Path) -> None:
    path.mkdir(mode=0o755)
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "activation_function": "relu",
                "bos_token_id": 2,
                "do_layer_norm_before": True,
                "dtype": "float32",
                "eos_token_id": 2,
                "ffn_dim": 512,
                "hidden_size": 256,
                "max_position_embeddings": 1024,
                "model_type": "opt",
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "pad_token_id": 1,
                "vocab_size": 248320,
                "word_embed_proj_dim": 256,
            }
        ),
        encoding="utf-8",
    )
    # Copy tokenizer assets so `vllm-rs` loads them directly from --model
    # without network access.
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy2(MODEL_ASSETS / filename, path / filename)


def chown_tree(path: Path, uid: int, gid: int) -> None:
    os.lchown(path, uid, gid)
    if path.is_dir() and not path.is_symlink():
        for entry in path.iterdir():
            chown_tree(entry, uid, gid)


def http_json(
    url: str, *, payload: dict | None = None, timeout: float = 60
) -> tuple[int, dict]:
    data = None
    headers: dict[str, str] = {}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["content-type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def main() -> int:
    rust_bin = os.environ.get("AI_INFRA_RUST_FRONTEND_BIN")
    if not rust_bin:
        raise RuntimeError(
            "AI_INFRA_RUST_FRONTEND_BIN must point to the compiled vllm-rs binary"
        )
    agent = pwd.getpwnam("agent")
    with tempfile.TemporaryDirectory(prefix="anthropic-rust-smoke-") as raw_root:
        root = Path(raw_root)
        os.chown(root, agent.pw_uid, agent.pw_gid)
        os.chmod(root, 0o700)
        model = root / "model"
        agent_home = root / "home"
        agent_tmp = root / "tmp"
        log_path = root / "server.log"
        write_dummy_model(model)
        agent_home.mkdir(mode=0o700)
        agent_tmp.mkdir(mode=0o700)
        chown_tree(model, agent.pw_uid, agent.pw_gid)
        chown_tree(agent_home, agent.pw_uid, agent.pw_gid)
        chown_tree(agent_tmp, agent.pw_uid, agent.pw_gid)
        port = free_port()
        environment = {
            "PATH": "/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(agent_home),
            "TMPDIR": str(agent_tmp),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "GLOO_SOCKET_IFNAME": "lo",
            "VLLM_CPU_KVCACHE_SPACE": "1",
            "VLLM_HOST_IP": "127.0.0.1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_USE_RUST_FRONTEND": "1",
            "VLLM_RUST_FRONTEND_PATH": rust_bin,
        }
        log_fd = os.open(
            log_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
        )
        os.fchown(log_fd, agent.pw_uid, agent.pw_gid)
        with os.fdopen(log_fd, "w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    "vllm",
                    "serve",
                    str(model),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--served-model-name",
                    MODEL_NAME,
                    "--chat-template",
                    str(MODEL_ASSETS / "chat_template.jinja"),
                    "--load-format",
                    "dummy",
                    "--dtype",
                    "float32",
                    "--max-model-len",
                    "1024",
                    "--max-num-batched-tokens",
                    "1024",
                    "--max-num-seqs",
                    "8",
                    "--enforce-eager",
                ],
                cwd=str(root),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                user=agent.pw_uid,
                group=agent.pw_gid,
                extra_groups=[],
            )
        try:
            wait_ready(port, process, log_path)
            models_status, models_body = http_json(
                f"http://127.0.0.1:{port}/v1/models"
            )
            chat_status, chat_body = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                payload={
                    "model": MODEL_NAME,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "RUST_SMOKE"}],
                },
            )
            log_text = read_log(log_path)
            checks = {
                "rust_frontend_dispatched": "Launching Rust frontend:" in log_text,
                "models": (
                    models_status == 200
                    and any(
                        item.get("id") == MODEL_NAME
                        for item in models_body.get("data", [])
                    )
                ),
                "chat_completions": (
                    chat_status == 200
                    and isinstance(chat_body.get("choices"), list)
                    and len(chat_body["choices"]) >= 1
                ),
            }
            print(
                json.dumps(
                    {
                        "frontend": "rust",
                        "env": "VLLM_USE_RUST_FRONTEND=1",
                        "checks": checks,
                    },
                    sort_keys=True,
                )
            )
            if not all(checks.values()):
                raise AssertionError(f"smoke checks failed: {checks}\n{log_text}")
            return 0
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
