# AI Infra Bench

**How much real AI infrastructure engineering work can frontier models solve?**

[Website and task registry](https://infrabench.ai/)

AI Infra Bench evaluates frontier models on real-world AI infrastructure engineering workloads spanning inference engines (`vllm`), post-training & RL frameworks (`nemo-gym`), and agent harnesses (`pi`). Tasks run inside frozen, offline Harbor containers with cutoff-bounded dependency locks, behavioral verifiers, and positive/negative validation controls.

New task proposals follow the **L1–L5 Core AI System Stack**. Existing tasks with the `agent_harness` domain remain supported. Tasks retired after reaching empirical frontier saturation (`>= 60%` pass rate at max-effort calibration; see [#244](https://github.com/ai-infra-bench/ai-infra-bench/issues/244)) are preserved in [`archived_tasks/`](archived_tasks/README.md) for historical reproducibility and excluded from active suite runs. See the [task scope](docs/SECONDARY_DEV_GUIDE.md#l1l5-core-ai-system-stack) and [contribution requirements](CONTRIBUTING.md).

## Architecture Overview

```text
.github/projects.json ──────┬──► .github/scripts/task_ci.py (validate / discover / cases / check-result)
.github/runner-classes.json ┘        │
  (+ local overlay via               ▼
   AI_INFRA_RUNNER_CLASSES_OVERLAY)  │
                                     ├──► tasks/<task-id>/
templates/                           │      ├── task.toml (schema 1.4 + [[verifier.collect]])
 ├── harbor-task/ (contract + TM-1..9)      ├── instruction.md
 ├── vllm-harbor-all-in-one/         │      ├── environment/ (Dockerfile, lock/, image-manifest.json)
 ├── pi-harbor-node/                 │      ├── solution/ (solve.sh, oracle.patch)
 └── python-harbor-nonroot/          │      ├── tests/ (root verifier + verifier_lib.py)
       (lock/generate/build/         │      └── validation/ (ci-cases.json v2 + patches/)
        verifier_lib.py)             │
                                     ▼
tools/ ─────────────────────► Harbor (0.22.0 baseline / 0.28.0 verified)
 ├── local_task_validation.py (--ci-parity, --harbor-bin)
 ├── local_agent_rollout.sh   (value-level secret redaction before log write)
 ├── rollout_hack_screen.py   (pi / python / general anti-cheat screen)
 ├── check_dependency_cutoff.py (PyPI + PyTorch wheel cutoff audit)
 ├── mine_pr_candidates.py    (paginated multi-infra PR miner)
 └── eval_receipt.py          (eval_receipt/v1 + Wilson CI / McNemar / Bootstrap / Pareto)
                                     │
                                     ▼
website/scripts/ ───────────► Task Registry & Leaderboard Generation
```

## Quickstart (Local CPU Task End-to-End)

Prerequisites: Linux (or macOS with Colima/Docker), Docker with `buildx`, Python 3.12+, Node 22+, and `uv` (or an installed `harbor` binary).

This example uses the existing CPU task `pi-background-processes`.

```bash
# 1. Clone and verify static repository contracts
git clone https://github.com/YOUR-GITHUB-ACCOUNT/ai-infra-bench.git
cd ai-infra-bench
python3 tools/benchctl.py doctor
python3 tools/benchctl.py validate

# 2. Build a CPU task image locally with an empty build context
TASK=pi-background-processes
IMAGE="ai-infra-bench/${TASK}:local"
docker buildx build --load --provenance=false \
  -t "$IMAGE" -f "tasks/${TASK}/environment/Dockerfile" \
  "$(mktemp -d)"

# 3. Validate base (expected reward 0) and oracle (expected reward 1) with CI resource parity
python3 tools/benchctl.py local-validate --ci-parity "$TASK" "$IMAGE" base oracle

# 4. Run one real-agent rollout (credentials in ~/.ai-infra-bench/rollout.env; redacted before logging)
python3 tools/benchctl.py rollout "$TASK" "$IMAGE" gpt-6.2-sol 0.05 codex

# 5. Screen the rollout trajectory + patch and emit a canonical eval_receipt/v1
JOB_DIR="$HOME/ai-infra-scratch/harbor-jobs/rollouts/<job-dir>"
python3 tools/benchctl.py hack-screen --json "$JOB_DIR"
python3 tools/benchctl.py receipt emit --hack-screen "$JOB_DIR" > receipt.json
python3 tools/benchctl.py receipt summarize receipt.json
```

## Stable Interfaces & Secondary-Development Contract

Downstream forks and contributors can rely on the following versioned interfaces:

| Interface | Location / Schema | Stability & Enforcement |
|---|---|---|
| Project registry | `.github/projects.json` (`ai_infra_bench_projects.v1`) | Single source of truth for `task_ci.py` and `website/scripts/generate-task-data.mjs` |
| Task manifest | `tasks/<slug>/task.toml` (`schema_version = "1.4"`) | Checked by `task_ci.py validate` and `tools/normalize_task_configs.py --check` |
| Validation matrix | `tasks/<slug>/validation/ci-cases.json` (`ai_infra_bench_validation_cases.v2`) | SHA-256 verified patches (`patches/*.patch`), binary integer `expected_reward` |
| Image provenance | `tasks/<slug>/environment/image-manifest.json` | Checked by `tools/normalize_image_manifests.py --check` and `task_ci.py validate` |
| Dependency lock | `environment/lock/manifest.json` + `requirements.txt` / `package-lock.json` | Inline Dockerfile lock verified against `requirements.txt`; cutoff audited by `tools/check_dependency_cutoff.py` |
| Artifact collector | `[[verifier.collect]]` in `task.toml` | Synced via `tools/sync_collect_hooks.py --check` |
| Runner classes | `.github/runner-classes.json` (`ai_infra_bench_runner_classes.v1`) | Extensible locally via `AI_INFRA_RUNNER_CLASSES_OVERLAY` |
| Eval receipt | `eval_receipt/v1` (`tools/eval_receipt.py`) | Canonical per-trial JSON receipt + statistical aggregator matching `website/scripts/leaderboard-statistics.mjs` |

## Harbor Support Matrix

| Harbor Version | Status | Notes |
|---|---|---|
| `0.22.0` | **CI Baseline** | Default in GitHub Actions workflows and `uvx --from harbor==0.22.0 harbor`; covered by `.github/scripts/tests/test_task_ci_harbor_compat.py` |
| `0.28.0` | **Verified** | Supported via `--harbor-bin` / `HARBOR_BIN`; `result.json` schema (`schema_version: 1`, `n_running_trials`, token/cost stats) covered in `test_task_ci_harbor_compat.py` and `tools/eval_receipt.py` |

## Local H20-3e Runner Overlay

Upstream CI defaults (`.github/runner-classes.json`) keep `CPU` and `A100` untouched. To validate or run GPU tasks locally on `H20-3e` hardware without editing `.github/runner-classes.json`, pass the provided overlay:

```bash
export AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.h20-3e.json
python3 .github/scripts/task_ci.py validate
```

## Fork & Upstream Sync Policy

- Keep upstream-compatible files (`.github/runner-classes.json`, existing `tasks/vllm-*` and `tasks/pi-*` tasks) cleanly isolated from local runner overlays (`examples/runner-classes.*.json`) and new project additions (`.github/projects.json`).
- All new Python tools under `tools/` and `templates/python-harbor-nonroot/` use Python 3.12+ stdlib only, provide `--help`, include offline unit tests under `tests/`, and are executed by `.github/workflows/ci-runner-tests.yml`.
- See [docs/SECONDARY_DEV_GUIDE.md](docs/SECONDARY_DEV_GUIDE.md), [templates/harbor-task/README.md](templates/harbor-task/README.md), and [CONTRIBUTING.md](CONTRIBUTING.md) for full contributor workflows and the formal verifier threat model (`TM-1`..`TM-9`).
- Attribution and third-party upstream project licenses are documented in [NOTICE](NOTICE) and [LICENSE](LICENSE).
