# ai-infra-bench/vllm-implement-derender-rust-serving

Implement `/v1/chat/completions/derender` and `/v1/completions/derender` in
vLLM's native Rust frontend. The task covers non-streaming text, reasoning/tool
parsing, logprobs/usage, and supported plain-text chunked processing with
client-carried state across independent server instances. Derender runs in
render-only mode without model weights or an inference engine.

## Environment

- vLLM Base: `e473e9036f979d546830aece9855027049faf0ba`.
- CPU only (`gpus = 0`): 8 CPUs, 16 GiB RAM, 50 GiB storage, no runtime
  network access, 10-hour agent budget, 2-hour verifier budget.
- Non-root agent execution (`user = "agent"`), root verifier
  (`user = "root"`, `network_mode = "no-network"`).
- Rust 1.95, Python 3.12.11, torch 2.13.0+cpu, transformers 5.16.1,
  tokenizers 0.23.2; pinned dependencies are in `environment/lock/`
  (cutoff `2026-09-05T07:29:49Z`).
- Qwen configuration, tokenizer and template metadata at
  `/opt/models/qwen-template`, pinned to
  `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`. No model tensors are included.

## Verification

The verifier stops any leftover `agent` processes, locks down `/tests` (`0700`
dirs / `0600` files), stages `/workspace/vllm/rust` into a root-owned
read-only snapshot, compiles `vllm-rs` and runs the `vllm-server` / `vllm-chat`
regression suites as unprivileged `agent` offline, copies the verified ELF into
a root-owned directory, and runs the 87 HTTP cases against independent
chrooted/seccomp-isolated native server instances. Rewards are published
atomically to `/logs/verifier/reward.txt` and `/logs/verifier/reward.json`
with mode `0644`.

Reward is `1` only when:

- `vllm-cmd` (`vllm-rs`) builds cleanly in release mode offline.
- `vllm-server` and `vllm-chat` library suites pass with at least 673 passed
  tests and zero failed, ignored, or filtered tests.
- All 87 unique HTTP cases in `test_derender_http.py`,
  `test_derender_stream.py`, and `test_derender_parsing.py` pass without
  errors or skips.

## Layout

```text
instruction.md              Task prompt and contract
task.toml                   Source, resources, security and collection hook
environment/                Self-contained Dockerfile, lock and image manifest
solution/                   Reference Rust patch and solve script
tests/                      Hardened verifier entrypoint and HTTP/regression tests
validation/                 v2 ci-cases.json and control patches (incl. anti-gaming)
```
