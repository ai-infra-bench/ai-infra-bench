# AI Infra Bench Secondary-Development Guide

This guide documents how to extend AI Infra Bench with new AI infrastructure projects, build hardened non-root Python tasks, run local H20-3e / Harbor 0.28.0 workflows, mine candidate PRs, and emit canonical `eval_receipt/v1` evaluation reports.

## L1–L5 Core AI System Stack

Task proposals focus on five areas.

- **L1 — Kernels, Quantization & Numerics.** GPU kernels, low-precision arithmetic, and numerical correctness.
- **L2 — AI Compilers & Graph Runtime.** Graph lowering, operator fusion, and graph capture and replay.
- **L3 — Communication, KV & Storage.** Collective communication, KV-cache transfer, and distributed checkpointing.
- **L4 — Distributed Training & Post-Training/RL.** Parallel training, rollout and trainer synchronization, and distributed loss computation.
- **L5 — Inference & Serving.** Request scheduling, prefix caching, and streaming responses.

Local C++/CPU inference engines (such as `llama.cpp`) are welcome alongside
GPU-backed L1–L5 workloads. Existing `agent_harness` tasks remain supported for
backward compatibility.

## Local Developer Checks

Run the local developer checks from the repository root.

```bash
python3 tools/benchctl.py doctor
python3 tools/benchctl.py doctor --json
python3 tools/benchctl.py validate
python3 tools/benchctl.py audit tasks/pi-background-processes
python3 tools/benchctl.py cutoff --help
python3 tools/benchctl.py mine --help
```

Doctor reports the configured runner overlay, daemon and Harbor versions, and source validation results using local tools. Run `python3 tools/benchctl.py normalize` after editing task metadata, collect hooks, or image manifests.

---

## 1. Adding a New Project (End-to-End Checklist)

Project names are governed by a single source of truth in `.github/projects.json` (`ai_infra_bench_projects.v1`).

1. **Register the project in `.github/projects.json`**:
   Add an entry keyed by its lowercase kebab-case keyword (used as `keywords[0]` in `task.toml`):
   ```json
   "sglang": {
     "repository": "sgl-project/sglang",
     "displayName": "SGLang",
     "defaultDomain": "inference",
     "license": "Apache-2.0"
   }
   ```
2. **Verify the website display helpers**. The domain fallback in `website/app/lib/task-filters.ts` and the display name in `website/app/lib/task-format.ts` read the registered `defaultDomain` and `displayName`. Set both fields for the new project and verify them with the website suite in step 5.
3. **Update attribution**:
   - Add the upstream repository URL and license to `NOTICE`.
4. **Update template documentation**:
   - Mention the newly registered project keyword in `templates/harbor-task/README.md` if appropriate.
5. **Run all required consistency checks**.
   ```bash
   python3 -B -m unittest discover -s .github/scripts/tests -v
   node --test website/scripts/project-registry.test.mjs
   python3 -B .github/scripts/task_ci.py validate
   (cd website && npm ci && npm run generate:tasks && npm run test:website)
   ```
   Both `.github/scripts/task_ci.py` and `website/scripts/generate-task-data.mjs` (via `website/scripts/project-registry.mjs`) automatically pick up `.github/projects.json` and fail loudly on any unknown project keyword.

---

## 2. Non-Root Python Tasks & Shared Verifier Hardening

For any Python AI-infra project (`verl`, `sglang`, `torchtitan`, `LMCache`, etc.), use `templates/python-harbor-nonroot/` instead of hand-writing Dockerfiles or copying process-cleanup shell scripts between tasks.

### Environment Recipe & Dependency Cutoff Audit

1. Create `tasks/<task-id>/environment/python-template.json` (schema `python_harbor_nonroot.v1`) and optional `environment/lock/extras.in`.
2. Resolve and verify the cutoff-bounded lockfile:
   ```bash
   python3 templates/python-harbor-nonroot/lock.py --task tasks/<task-id>
   python3 templates/python-harbor-nonroot/lock.py --task tasks/<task-id> --check
   ```
3. Independently audit upload timestamps for every pinned package against `metadata.dependency_cutoff`:
   ```bash
   python3 tools/check_dependency_cutoff.py --task tasks/<task-id> --cache /tmp/cutoff-cache.json
   ```
4. Generate and verify the deterministic empty-context, non-root, non-shallow Dockerfile:
   ```bash
   python3 templates/python-harbor-nonroot/generate.py --task tasks/<task-id>
   python3 templates/python-harbor-nonroot/generate.py --task tasks/<task-id> --check
   ```
5. Build with an empty context and update `environment/image-manifest.json`:
   ```bash
   python3 templates/python-harbor-nonroot/build.py --task tasks/<task-id>
   ```
6. Synchronize config order, collect hooks, and static contracts:
   ```bash
   python3 tools/sync_collect_hooks.py
   python3 tools/normalize_task_configs.py
   python3 tools/normalize_image_manifests.py --check
   python3 .github/scripts/task_ci.py validate <task-id>
   ```

### Using `templates/python-harbor-nonroot/verifier_lib.py`

Import `verifier_lib.py` inside your task's root-owned verifier runner to satisfy the formal threat model (`TM-1`..`TM-9` in `templates/harbor-task/README.md`):

- `terminate_agent_processes(agent_uid)` — convergent two-clean-scan `/proc` cleanup with startup-time-bounded keepalive exemption (`TM-2`).
- `copy_tree_nofollow(src_dir, dst_dir)` — safe `O_NOFOLLOW | O_NONBLOCK` + `fstat` read-only snapshot (`0555`/`0444`), rejecting symlinks and FIFOs without ever running `chmod` on agent-owned trees (`TM-3`).
- `run_unprivileged_observation_worker(...)` — `setpriv` + `env -i` + `python3 -I` observation-only worker with the candidate snapshot appended **after** stdlib and root-owned `site-packages` (`TM-1`, `TM-4`, `TM-5`, `TM-6`, `TM-7`).
- Use `sanitize_verifier_log_dir(log_dir)` at startup and `write_reward_atomic(path, value)` to publish both reward formats (`TM-8` and `TM-9`).

---

## 3. Local H20-3e Overlay & Harbor 0.28.0 Workflow

### Local Runner Overlay (`H20-3e`)

Do not edit `.github/runner-classes.json` for local-only GPU hardware. Instead, pass an overlay JSON via `AI_INFRA_RUNNER_CLASSES_OVERLAY`:

```bash
export AI_INFRA_RUNNER_CLASSES_OVERLAY=examples/runner-classes.h20-3e.json
python3 .github/scripts/task_ci.py validate
```

### CI-Parity Local Validation & Harbor Version Selection

Use `tools/local_task_validation.py` with `--ci-parity` to match GitHub Actions container limits (`--cpus limit --memory limit`, plus `--override-cpus 4` for CPU tasks), and `--harbor-bin` to test against either Harbor `0.22.0` or `0.28.0`:

```bash
# Harbor 0.22.0 baseline (via uvx)
python3 tools/local_task_validation.py --ci-parity \
  --harbor-bin "uvx --from harbor==0.22.0 harbor" \
  pi-background-processes ai-infra-bench/pi-background-processes:local

# Harbor 0.28.0 local binary
python3 tools/local_task_validation.py --ci-parity \
  --harbor-bin harbor \
  pi-background-processes ai-infra-bench/pi-background-processes:local
```

### Real-Agent Rollouts, Hack Screening & Evaluation Receipts

```bash
# 1. Run rollout (see CONTRIBUTING.md §4 for >=4 frontier runs across 2+ families at high reasoning effort;
#    secret values from $ROLLOUT_ENV and env are redacted BEFORE writing .harbor.log)
HARBOR_BIN=harbor \
  tools/local_agent_rollout.sh pi-background-processes ai-infra-bench/pi-background-processes:local gpt-6.2-sol 0.05 codex

# 2. Screen trajectory + submission patch (exit 0 = clean, exit 1 = hits require human review)
python3 tools/rollout_hack_screen.py --json <harbor-job-dir>

# 3. Emit canonical eval_receipt/v1 and aggregate statistics (Wilson 95% CI, McNemar, Bootstrap, Pareto)
python3 tools/eval_receipt.py emit --hack-screen <harbor-job-dir> --output receipts.json
python3 tools/eval_receipt.py summarize receipts.json
```

---

## 4. L1–L5 PR Candidate Mining

Use `tools/mine_pr_candidates.py` with `tools/miner_repos.default.json` (or a custom repo config) to discover and score merged PRs across AI-infra repositories with GraphQL cursor pagination, `pre_merge_parent_commit` capture, and explicit partial-failure tracking:

```bash
python3 tools/mine_pr_candidates.py \
  --config tools/miner_repos.default.json \
  --since 2025-06-01 \
  --max-pages 2 \
  --strict \
  --output pr-candidates.json
```

---

## 5. Task Config Count vs. Image Manifest Count

When running repository normalizers:

```bash
python3 tools/normalize_task_configs.py --check
python3 tools/sync_collect_hooks.py --check
python3 tools/normalize_image_manifests.py --check
```

You will observe that `normalize_task_configs.py` and `sync_collect_hooks.py` report `N + 1` configs (for example, **39** configs when `tasks/` contains **38** tasks), while `normalize_image_manifests.py` reports `N` manifests (**38** manifests). This difference is intentional:

- `tools/normalize_task_configs.py` and `tools/sync_collect_hooks.py` intentionally include the scaffolding template `templates/harbor-task/task.toml` alongside every materialized `tasks/*/task.toml` so the template stays formatted and synchronized.
- `templates/harbor-task/` is a blank template without a built Docker image, so it has no `environment/image-manifest.json`; `tools/normalize_image_manifests.py` validates only materialized tasks under `tasks/*/environment/image-manifest.json`.
