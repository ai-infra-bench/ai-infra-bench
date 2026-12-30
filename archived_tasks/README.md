# Archived Tasks

This directory preserves benchmark tasks retired from the active [`tasks/`](../tasks/) suite.

## Retirement Policy

Tasks are archived from `tasks/` and moved here intact for three reasons:

1. **Empirical saturation (Issue #244):** To keep the active `tasks/` suite focused on discriminative frontier AI infrastructure engineering workloads (target band: `> 0%` and `<= 50%` pass rate with zero verifier false negatives), tasks that reach a `>= 60%` empirical pass rate under max-effort frontier calibration (`GPT-6.3-Astra --effort xhigh` or `Claude Fable 5.2 --effort max`, `k = 5`, `timeout_multiplier = 0.2`, or `>= 60%` across `k = 4` / `k = 8` calibration trials) are retired and tracked for optional v2 hardening in [Issue #244](https://github.com/ai-infra-bench/ai-infra-bench/issues/244).
2. **Scope alignment to the L1–L5 Core AI System Stack:** Legacy application-layer agent/UI/MCP harness tasks (`L6 agent/UI/MCP`) and API/tool-parser translation glue tasks (`S2 API/tool-parser translation`) are retired from the active suite so `tasks/` focuses on core L1–L5 AI infrastructure engineering workloads (kernels, compilers, KV cache/storage, distributed training/RL, and serving engines/supervisors).
3. **Suite quality & execution realism purification:** Tasks whose verifiers rely on synthetic cost simulators, mocked/unexecuted kernel AST matching, greenfield non-upstream components, or narrow configuration/dispatch plumbing are archived intact so the active suite stays anchored on real upstream systems execution and grounded physical metrics.

- **Reproducibility & historical reference:** Every retired task retains its complete Harbor task directory (`task.toml`, `instruction.md`, `environment/`, `solution/`, `tests/`, and `validation/`) so historical evaluations and audits remain reproducible.
- **Excluded from active suite workflows:** Active CI validation (`task_ci.py validate`), task/manifest normalizers (`tools/normalize_*.py`, `tools/sync_collect_hooks.py`), and website active task catalog generation (`website/scripts/generate-task-data.mjs`) operate exclusively on `tasks/`.

## Scope-Retired Tasks (12 Total)

### Category: `L6 agent/UI/MCP` (8 tasks)

| Task | Project | Domain | Type | Hardware | Original PR / Contributor Credit |
| --- | --- | --- | --- | --- | --- |
| `mcp-streamable-http-session-recovery` | MCP TypeScript SDK | `agent_harness` | `bugfix` | CPU | [#135](https://github.com/ai-infra-bench/ai-infra-bench/pull/135) (@Wenrui-Fang) |
| `pi-agent-trace` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu) |
| `pi-background-fork` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu) |
| `pi-background-processes` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu) |
| `pi-context-management` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu), [#110](https://github.com/ai-infra-bench/ai-infra-bench/pull/110) (@ldlbest) |
| `pi-plan-mode` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu) |
| `pi-safe-file-rollback` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu) |
| `pi-subagent-live-messaging` | pi | `agent_harness` | `feature` | CPU | [#108](https://github.com/ai-infra-bench/ai-infra-bench/pull/108) (@Andyyesiyu), [#110](https://github.com/ai-infra-bench/ai-infra-bench/pull/110) (@ldlbest) |

### Category: `S2 API/tool-parser translation` (4 tasks)

| Task | Project | Domain | Type | Hardware | Original PR / Contributor Credit |
| --- | --- | --- | --- | --- | --- |
| `nemo-gym-anthropic-responses-bridge` | NeMo Gym | `training` | `feature` | CPU | [#109](https://github.com/ai-infra-bench/ai-infra-bench/pull/109) (@ldlbest) |
| `vllm-implement-anthropic-rust-serving` | vLLM | `inference` | `feature` | CPU | [#48](https://github.com/ai-infra-bench/ai-infra-bench/pull/48) (@0x404), [#236](https://github.com/ai-infra-bench/ai-infra-bench/pull/236) (@haorandai) |
| `vllm-responses-compound-tool-deltas` | vLLM | `inference` | `bugfix` | CPU | [#17](https://github.com/ai-infra-bench/ai-infra-bench/pull/17) (@0x404), [#36](https://github.com/ai-infra-bench/ai-infra-bench/pull/36) (@0x404) |
| `vllm-rust-tool-entity-preservation` | vLLM | `inference` | `bugfix` | CPU | [#21](https://github.com/ai-infra-bench/ai-infra-bench/pull/21) (@0x404), [#37](https://github.com/ai-infra-bench/ai-infra-bench/pull/37) (@0x404) |

## Empirically Saturated Tasks (23 Total, Issue #244)

### Bucket A — GPU Kernels & Multimodal Memory (4 tasks)

| Task | Project | Domain | Type | Hardware | Empirical Saturation Summary |
| --- | --- | --- | --- | --- | --- |
| `vllm-deterministic-bmm-batch-scaling` | vLLM | `inference` | `performance` | 1× GPU | `5/5` (`100.0%`) saturated under max-effort calibration |
| `vllm-fused-moe-config-lifecycle` | vLLM | `inference` | `bugfix` | 1× GPU | `8/8` (`100.0%`) saturated under frontier calibration |
| `vllm-multimodal-merge-memory` | vLLM | `inference` | `performance` | 1× GPU | `5/5` (`100.0%`) saturated under max-effort calibration |
| `vllm-streaming-session-continuation` | vLLM | `inference` | `feature` | 1× GPU | `3/5` (`60.0%`) saturated under max-effort calibration |

### Bucket B — KV Cache / LMCache / Mooncake Concurrency (7 tasks)

| Task | Project | Domain | Type | Hardware | Empirical Saturation Summary |
| --- | --- | --- | --- | --- | --- |
| `lmcache-l2-write-backpressure` | LMCache | `inference` | `bugfix` | CPU | `5/5` (`100.0%`) saturated under max-effort calibration |
| `vllm-mooncake-hybrid-pd-layout` | vLLM | `inference` | `feature` | CPU | `4/5` (`80.0%`) fair pass after verifier fix |
| `vllm-remote-kv-idle-overhead` | vLLM | `inference` | `performance` | CPU | `5/5` (`100.0%`) saturated under max-effort calibration |
| `vllm-kv-connector-lifecycle` | vLLM | `inference` | `bugfix` | CPU | `5/5` (`100.0%`) saturated under max-effort calibration |
| `vllm-persistent-kv-layout-namespace` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-kv-admission-thrashing` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-mooncake-eagle-load-mask` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |

### Bucket C — Serving Scheduler & Request Lifecycle (7 tasks)

| Task | Project | Domain | Type | Hardware | Empirical Saturation Summary |
| --- | --- | --- | --- | --- | --- |
| `vllm-minimax-m3-streaming-reasoning` | vLLM | `inference` | `bugfix` | CPU | `4/5` (`80.0%`) saturated under max-effort calibration |
| `vllm-multimodal-encoder-cache-accounting` | vLLM | `inference` | `bugfix` | CPU | `4/5` (`80.0%`) saturated under max-effort calibration |
| `vllm-request-lifecycle-leak` | vLLM | `inference` | `bugfix` | CPU | `7/8` (`87.5%`) saturated under frontier calibration |
| `vllm-async-kv-token-accounting` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-concurrent-config-refresh` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-async-spec-placeholder-discard` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-anthropic-inline-system-template` | vLLM | `inference` | `bugfix` | CPU | `3/4`–`4/4` (`75.0%`–`100.0%`) saturated under frontier calibration |

### Bucket D — Cross-Process Serialization & Multimodal Pipelines (4 tasks)

| Task | Project | Domain | Type | Hardware | Empirical Saturation Summary |
| --- | --- | --- | --- | --- | --- |
| `vllm-ray-zero-copy-logprobs` | vLLM | `inference` | `bugfix` | CPU | `8/8` (`100.0%`) saturated under frontier calibration |
| `vllm-tokenizer-pickle-threadpool` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-pyav-target-frame-selection` | vLLM | `inference` | `bugfix` | CPU | `4/4` (`100.0%`) saturated under frontier calibration |
| `vllm-asr-chunk-spacing` | vLLM | `inference` | `bugfix` | CPU | `3/4`–`4/4` (`75.0%`–`100.0%`) saturated under frontier calibration |

### Bucket E — Distributed RL / Training (1 task)

| Task | Project | Domain | Type | Hardware | Empirical Saturation Summary |
| --- | --- | --- | --- | --- | --- |
| `verl-ppo-clip-score-centering` | verl | `training` | `feature` | CPU | `6/6` (`100.0%`) / `7/8` (`87.5%`) saturated under frontier calibration |

## Suite Quality & Execution Realism Retired Tasks (9 Total)

| Task | Project | Domain | Type | Hardware | Archival Reason |
| --- | --- | --- | --- | --- | --- |
| `helion-triton-reduction-splits` | Helion | `training` | `feature` | CPU | Mocked ROCm AST pattern matching without kernel execution |
| `lmcache-multitier-eviction-store-prefetch` | LMCache | `inference` | `performance` | CPU | Synthetic tier/cost simulator disconnected from real storage latency |
| `lmcache-multiworker-chaos-supervisor` | LMCache | `inference` | `performance` | CPU | Greenfield HTTP supervisor component absent from upstream LMCache |
| `megatron-disagg-pd-routing-and-handoff-scheduler` | Megatron-LM | `training` | `performance` | CPU | Synthetic tick simulator with high heuristic sensitivity |
| `vllm-coupled-chunked-prefill-lora-slo-scheduler` | vLLM | `inference` | `performance` | CPU | Synthetic step-duration and swap-cost model without real execution |
| `vllm-dp-multi-port-supervisor` | vLLM | `inference` | `feature` | CPU | Process-supervision CLI plumbing over mocked engine fixtures |
| `vllm-modular-moe-config-ownership` | vLLM | `inference` | `bugfix` | 1× GPU | Narrow 19-line configuration threading plumbing |
| `vllm-mooncake-eagle-mamba-partial-tail` | vLLM | `inference` | `bugfix` | CPU | Corner-case plumbing verified over mocked store and engine objects |
| `vllm-runner-v2-selection` | vLLM | `inference` | `bugfix` | 1× GPU | Configuration predicate dispatch plumbing |
