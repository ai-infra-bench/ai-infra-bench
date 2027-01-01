# AI Infra Bench

**How much real AI infrastructure engineering work can frontier models solve?**

[Website and task registry](https://infrabench.ai/)

AI Infra Bench evaluates frontier models on real-world AI infrastructure engineering problems spanning the **L1–L5 Core AI System Stack**. Active tasks under `tasks/` span `vLLM`, `LMCache`, `Megatron-LM`, `TRL`, and `Helion`, with ongoing L1–L5 expansion targeting `SGLang`, `llama.cpp`, `PyTorch Inductor`, `Triton`, `NCCL`, `TorchTitan`, and `FlashAttention` ([#232](https://github.com/ai-infra-bench/ai-infra-bench/issues/232)–[#235](https://github.com/ai-infra-bench/ai-infra-bench/issues/235)). Retired and scope-archived tasks (including historical `pi`, `MCP TypeScript SDK`, `NeMo Gym`, `verl`, and saturated tasks) are preserved intact under [`archived_tasks/`](archived_tasks/README.md).

Every task runs inside a frozen, offline, non-root [Harbor](https://github.com/harbor-framework/harbor) container with cutoff-bounded dependency locks, behavioral end-to-end verifiers, and positive/negative validation controls.

## Task Scope — L1–L5 Core AI System Stack

| Layer | Scope | Merged in `tasks/` | Target Expansion (`#232`–`#235`) | Hardware Tiers |
|---|---|---|---|---|
| **L1** | Kernels, Quantization & Numerics | `vLLM` (CUDA MoE routing) | `FlashAttention`, `CUTLASS`, `Triton` | `A100` (1–4 GPUs), non-A100 overlays (`B200`, `Ascend`) |
| **L2** | AI Compilers & Graph Runtime | `Helion` | `PyTorch Inductor`, `Triton` | `CPU`, `A100` (1–4 GPUs) |
| **L3** | Communication, KV Cache & Storage | `LMCache`, `vLLM` (KV offload / Mooncake / prefix cache) | `Mooncake`, `NCCL` | `CPU`, `A100` (1–4 GPUs) |
| **L4** | Distributed Training & Post-Training / RL | `Megatron-LM`, `TRL` | `TorchTitan`, `verl` | `CPU`, `A100` (1–4 GPUs) |
| **L5** | Inference & Serving Engines | `vLLM` | `SGLang`, `llama.cpp` | `CPU`, `A100` (1–4 GPUs) |

Historical `agent_harness` tasks (`pi`, `MCP TypeScript SDK`) and retired API/tool-parser glue tasks are preserved intact in [`archived_tasks/`](archived_tasks/README.md), while active benchmark expansion focuses on L1–L5. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [L1–L5 stack overview](docs/SECONDARY_DEV_GUIDE.md#l1l5-core-ai-system-stack).

## Benchmark Curation & Difficulty Calibration

- **Two complementary first-class scoring tracks:** AI Infra Bench actively maintains both **strict binary `0/1`** (ideal for exact correctness, compiler soundness, concurrency/state-machine bugfixes, and indivisible protocol or security invariants) and **opt-in deterministic `[0, 1]` continuous rubrics** (hard-gated Mode A Roofline for performance/kernel tasks and hard-gated Mode B Weighted Executable Milestones for complex multi-stage systems tasks; 100% executable offline checks, zero LLM-as-a-Judge). All new and retrofitted L1–L5 tasks follow the four PR acceptance gates and scoring contracts in [`docs/TASK_QUALITY_RUBRIC.md`](docs/TASK_QUALITY_RUBRIC.md).
- **Target calibration band:** New and retrofitted tasks are calibrated to achieve strictly `> 0%` and `<= 50%` full-solve rate at `k = 5` (`1/5` or `2/5`) — or stay within the non-saturated rubric score band — under max-effort frontier models (`GPT-6.3-Astra` with Harbor `reasoning_effort=xhigh`, e.g., `ROLLOUT_HARBOR_ARGS="--ak reasoning_effort=xhigh"`, or `Claude Fable 5.2` at max reasoning effort) at `timeout_multiplier = 0.2` (2 hours), with zero verifier false negatives.
- **Saturation and retirement:** Tasks reaching `>= 60%` (`>= 3/5`) full-solve under max-effort evaluation are classified as saturated and retired from the active suite into [`archived_tasks/`](archived_tasks/README.md) (preserved intact for historical reproducibility; see [#244](https://github.com/ai-infra-bench/ai-infra-bench/issues/244)) so the benchmark remains discriminative as frontier capability advances.
- **Dual reporting & active trackers:** Even continuous-rubric tasks preserve a crisp `0/1` `Full-Solve Rate` alongside `Mean Score`: `tools/eval_receipt.py` outputs both `mean_score` (`[0, 1]` with 95% bootstrap CI) and `full_solve_rate`, and `website/scripts/leaderboard-statistics.mjs` provides parity helpers (`continuousScoreStatistics`, `bootstrapMeanCi95`) ready for continuous-rubric leaderboard views as tasks adopt `reward_type: "float"`. Ongoing difficulty hardening and L1–L5 coverage expansion are tracked in [#232](https://github.com/ai-infra-bench/ai-infra-bench/issues/232)–[#235](https://github.com/ai-infra-bench/ai-infra-bench/issues/235) and [#244](https://github.com/ai-infra-bench/ai-infra-bench/issues/244).

## Repository Layout

```text
.
├── tasks/          # Active tasks (task.toml, instruction.md, environment/, solution/, tests/, validation/)
├── archived_tasks/ # Retired saturated and scope-archived tasks preserved intact for historical reproducibility (see archived_tasks/README.md)
├── templates/      # Shared Harbor contract (harbor-task/) and non-root builders (python-harbor-nonroot/, vllm-harbor-all-in-one/, pi-harbor-node/)
├── tools/          # Local CLI (benchctl.py), CI-parity validator, rollout runner, hack screen, cutoff audit, PR miner, eval_receipt/v1
├── examples/       # Local runner-class overlays for non-A100 accelerators (runner-classes.*.json)
├── website/        # Task registry and leaderboard generation
├── .github/        # CI validator (scripts/task_ci.py), project registry, runner classes, and GPU runner docs
└── docs/           # Contributor and developer guides
```

## Quickstart (Local End-to-End CPU Task)

Prerequisites: Linux (or macOS with Colima/Docker), Docker with `buildx`, Python 3.12+, Node 22+, and `uv` (or an installed `harbor` binary).

This example uses the active CPU task `vllm-mooncake-eagle-mamba-partial-tail`:

```bash
# 1. Clone and verify static repository contracts
git clone https://github.com/ai-infra-bench/ai-infra-bench.git
cd ai-infra-bench
python3 tools/benchctl.py doctor
python3 tools/benchctl.py validate

# 2. Build the CPU task image locally with an empty build context
TASK=vllm-mooncake-eagle-mamba-partial-tail
IMAGE="ai-infra-bench/${TASK}:local"
docker buildx build --load --provenance=false \
  -t "$IMAGE" -f "tasks/${TASK}/environment/Dockerfile" \
  "$(mktemp -d)"

# 3. Validate base (expected reward 0) and oracle (expected reward 1) with CI resource parity
python3 tools/benchctl.py local-validate --ci-parity "$TASK" "$IMAGE" base oracle

# 4. Run one max-effort frontier rollout (timeout_multiplier = 0.2 -> 2h; credentials in ~/.ai-infra-bench/rollout.env)
ROLLOUT_HARBOR_ARGS="--ak reasoning_effort=xhigh" \
  python3 tools/benchctl.py rollout "$TASK" "$IMAGE" openai/gpt-6.3-astra 0.2 codex

# 5. Screen the rollout trajectory + patch and emit a canonical eval_receipt/v1
JOB_DIR="$HOME/ai-infra-scratch/harbor-jobs/rollouts/<job-dir>"
python3 tools/benchctl.py hack-screen --json "$JOB_DIR"
python3 tools/benchctl.py receipt emit --hack-screen "$JOB_DIR" > receipt.json
python3 tools/benchctl.py receipt summarize receipt.json
```

## Core Contracts, Runner Overlays & Harbor Support

| Interface | Location / Schema | Stability & Enforcement |
|---|---|---|
| Project registry | `.github/projects.json` (`ai_infra_bench_projects.v1`) | Single source of truth for `task_ci.py` and `website/scripts/generate-task-data.mjs` |
| Task manifest | `tasks/<slug>/task.toml` (`schema_version = "1.4"`) | Checked by `task_ci.py validate` and `tools/normalize_task_configs.py --check` |
| Validation matrix | `tasks/<slug>/validation/ci-cases.json` (`ai_infra_bench_validation_cases.v2`) | SHA-256 verified patches (`patches/*.patch`); strict binary `0`/`1` by default, opt-in `reward_type: "float"` with `oracle_expected_reward` / `oracle_reward_tolerance` and atomic `rubric` sub-scores |
| Image provenance | `tasks/<slug>/environment/image-manifest.json` | Checked by `tools/normalize_image_manifests.py --check` and `task_ci.py validate` |
| Dependency lock | `environment/lock/manifest.json` + `requirements.txt` / `package-lock.json` | Inline Dockerfile lock verified against lockfile; cutoff audited by `tools/check_dependency_cutoff.py` |
| Artifact collector | `[[verifier.collect]]` in `task.toml` | Synced via `tools/sync_collect_hooks.py --check` |
| Runner classes | `.github/runner-classes.json` (`ai_infra_bench_runner_classes.v1`) | Provisioned CI classes (`CPU`, `A100`), extensible locally via `AI_INFRA_RUNNER_CLASSES_OVERLAY` |
| Eval receipt | `eval_receipt/v1` (`tools/eval_receipt.py`) | Canonical per-trial JSON receipt + statistical aggregator matching `website/scripts/leaderboard-statistics.mjs` |

### Harbor Support Matrix

| Harbor Version | Status | Notes |
|---|---|---|
| `0.22.0` | **CI Baseline** | Default in GitHub Actions workflows and `uvx --from harbor==0.22.0 harbor`; covered by `.github/scripts/tests/test_task_ci_harbor_compat.py` |
| `0.28.0` | **Verified** | Supported via `--harbor-bin` / `HARBOR_BIN`; `result.json` schema (`schema_version: 1`, `n_running_trials`, token/cost stats) covered in `test_task_ci_harbor_compat.py` and `tools/eval_receipt.py` |

### Non-A100 Local Runner Overlays

`.github/runner-classes.json` lists only runner classes currently provisioned in GitHub Actions (`CPU` and `A100`). To validate non-A100 accelerator tasks locally without modifying `.github/runner-classes.json`, pass an overlay under `examples/runner-classes.*.json` (such as `examples/runner-classes.b200.json` or `examples/runner-classes.ascend.json`) via `AI_INFRA_RUNNER_CLASSES_OVERLAY`:

```bash
AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.b200.json \
  python3 .github/scripts/task_ci.py validate
```

See [`.github/GPU-RUNNERS.md`](.github/GPU-RUNNERS.md#onboarding-non-a100-accelerator-runners-142) for runner-class schema rules and onboarding requirements.

## Documentation & License

- Two-layer task quality gates & deterministic `[0, 1]` continuous rubric standard: [`docs/TASK_QUALITY_RUBRIC.md`](docs/TASK_QUALITY_RUBRIC.md)
- Contributor workflow, trial reporting, and pull-request requirements: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Harbor task specification, validation layout, and verifier threat model (`TM-1`..`TM-9`): [`templates/harbor-task/README.md`](templates/harbor-task/README.md)
- Project onboarding, non-root Python templates, and local developer workflows: [`docs/SECONDARY_DEV_GUIDE.md`](docs/SECONDARY_DEV_GUIDE.md)
- License and upstream project attributions: [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)
