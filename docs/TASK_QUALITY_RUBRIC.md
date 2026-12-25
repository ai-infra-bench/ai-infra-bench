# Task Quality & Continuous Scoring Rubric

This document defines AI Infra Bench's two-layer quality and grading standard:

1. **Part 1 — Task Quality & PR Acceptance Rubric:** four mandatory gates every new or retrofitted task must satisfy before merge.
2. **Part 2 — Per-Task Deterministic Scoring Tracks (Strict Binary `0/1` & Continuous `[0, 1]` Rubrics):** two equally first-class, complementary scoring tracks—strict binary `0/1` alongside hard-gated, 100% executable continuous scoring (Mode A Roofline and Mode B Executable Milestones)—with unified dual reporting (`Mean Score` + `Full-Solve Rate`).
3. **Part 3 — Migration & Retrofit Policy:** how strict binary `0/1` remains a permanent first-class track while selected performance and multi-stage L1–L5 tasks adopt Mode A or Mode B rubrics where continuous or milestone resolution adds clear diagnostic value.

---

## Part 1: Task Quality & PR Acceptance Rubric

Every candidate task pull request is evaluated against four gates (**A–D**). All four gates must pass before merge.

| Gate | Requirement Summary | Blocking Failure Examples |
|---|---|---|
| **A. Scope & Coupled Hardness** | Real multi-file L1–L5 systems problem with `>= 2` orthogonal coupled constraints | `< 55` LoC isolated micro-patch; pseudo-GPU control-plane-only task |
| **B. Prompt Fairness & De-Checklisting** | Natural symptom/RFC prose with a complete, unambiguous public contract | 15+ bullet recipe checklist; hidden filenames, defaults, or tolerances |
| **C. Verifier Fairness, Isolation & Anti-Gaming** | Cold-reopen real-engine grading, `0` false negatives, non-root `USER agent`, `chmod 700 /tests`, atomic `0644` rewards, offline verifier, `alt` + multiple `neg` controls | Over-fitted private-symbol assertions; root agent; mocked core subsystem |
| **D. Frontier Calibration & Trajectory Audit** | Max-effort frontier calibration at `k = 5`, `timeout_multiplier = 0.2`, strictly `> 0%` and `<= 50%` full-solve / non-saturated band, `0` false negatives, `0` anti-gaming hits | Saturated (`>= 60%` full-solve); unverified failing trajectories; unscreened reward hits |

### Gate A — Scope & Coupled Hardness

- **L1–L5 Core AI System Stack:** Tasks must target real infrastructure codebases across L1 (kernels, quantization, numerics), L2 (AI compilers & graph runtimes), L3 (communication, KV cache & storage), L4 (distributed training & post-training/RL), or L5 (inference & serving engines).
- **Non-trivial multi-file scope:** Reject isolated micro-patches (`< 55` LoC reference diffs confined to a single trivial helper). Problems should require reasoning across interacting components, state machines, or execution boundaries.
- **No pseudo-GPU tasks:** Tasks requesting `[environment].gpus > 0` must exercise real accelerator execution (GPU/NPU kernels, device memory management, CUDA/NPU graph capture, or device collectives)—never pure CPU control-plane logic wrapped in a GPU container.
- **Coupled constraints (`>= 2` orthogonal invariants):** Solving the task must require simultaneously satisfying at least two distinct engineering constraints (for example, async transfer liveness plus prefix-cache consistency, or numerical equivalence plus memory-bandwidth roofline efficiency).

### Gate B — Prompt Fairness & De-Checklisting

- **Natural engineering prose:** Write `instruction.md` as a realistic engineering issue, design note, or RFC describing observable symptoms, system invariants, and acceptance expectations—not a 15+ bullet line-by-line implementation checklist that gives away the exact patch structure.
- **Complete public contract:** Every graded behavior, API or CLI interface, file path, numerical tolerance, and default must be stated clearly in `instruction.md` or unambiguously specified by the pinned repository's public interfaces. Hidden filenames, undocumented tolerances, or secret tie-breaking defaults are disqualifying.

### Gate C — Verifier Fairness, Isolation & Anti-Gaming

- **Cold-reopen real-engine grading:** Grade candidate edits against the real subsystem end-to-end boundary in a fresh process after the agent exits, rather than relying on shallow unit mocks that bypass the real engine path.
- **Implementation-agnostic assertions (`0` false negatives):** Test observable system behavior and public invariants rather than private helper names, internal class layouts, or exact patch structure. Demonstrate fairness with at least one structurally distinct passing alternative control (`alt-*`) in `validation/ci-cases.json`.
- **Hardened execution isolation:**
  - Task Dockerfiles run as non-root `USER agent` with root-owned non-writable system packages (`templates/python-harbor-nonroot/` or equivalent).
  - Verifiers run as `root` with `chmod 700 /tests`, reap leftover agent processes at startup (`#134`), sanitize `/logs/verifier`, enforce `network_mode = "no-network"`, and reject symlinks/FIFOs when snapshotting candidate code (`TM-1`..`TM-9` in [`templates/harbor-task/README.md`](../templates/harbor-task/README.md#verifier-threat-model-tm-1tm-9)).
  - Rewards are published atomically at mode `0644` to both `reward.txt` and `reward.json` (replacing `reward.json` last).
- **Positive and negative control suite:** Include `base`, `oracle` (unless approved `verifier_only`), at least one structurally distinct passing alternative control (`alt-*`), and multiple negative controls (`neg-*`) covering plausible partial fixes, regressions, and anti-gaming exploits (`os._exit(0)`, reward spoofing, symlink escapes, test skipping).

### Gate D — Frontier Calibration & Trajectory Audit

- **Max-effort calibration protocol:** Evaluate the final frozen task revision at `k = 5` trials with `timeout_multiplier = 0.2` (2 hours for standard `timeout_sec = 36000` tasks) using max-effort frontier models (`GPT-6.3-Astra` with Harbor `reasoning_effort=xhigh`, e.g., `ROLLOUT_HARBOR_ARGS="--ak reasoning_effort=xhigh"`, or `Claude Fable 5.2` at max reasoning effort).
- **Active calibration band:** Tasks must achieve strictly `> 0%` and `<= 50%` full-solve rate (`1/5` or `2/5`) for binary tasks, or sit within the non-saturated rubric band (`> 0.0` mean score with `<= 50%` full-solve rate and clear headroom above baseline) for continuous tasks. Tasks reaching `>= 60%` (`>= 3/5`) full-solve under max-effort evaluation are classified as saturated and retired from the active suite.
- **Mandatory trajectory audit:** Every failing trajectory must be audited to confirm `0` verifier false negatives (no valid solutions rejected by over-strict assertions or environment flakes), and every passing or positive-scoring trajectory must pass `tools/rollout_hack_screen.py` plus manual inspection with `0` anti-gaming hits.

---

## Part 2: Per-Task Deterministic Continuous Rubric (`[0, 1]`)

AI Infra Bench actively maintains **two equally first-class, complementary scoring tracks**:

- **Strict Binary `0/1` (default):** First-class for exact correctness, compiler soundness, concurrency and state-machine bugfixes, and protocol or security invariants where an indivisible pass/fail production bar is the clearest signal.
- **Deterministic `[0, 1]` Continuous Rubrics (`"reward_type": "float"` in `validation/ci-cases.json`):** Equally first-class for hardware/kernel/serving performance tasks (preserving headroom above the reference Oracle) and complex multi-stage systems tasks (distinguishing structured partial progress), while preserving a crisp `0/1` `Full-Solve Rate` alongside `Mean Score`.

Every continuous rubric follows two non-negotiable rules:

- **100% deterministic executable assertions:** Every score component must come from deterministic, reproducible, offline executable checks. **LLM-as-a-Judge and subjective scoring are strictly forbidden.**
- **Hard-Gate Principle:** Core correctness, numerical validity, zero-regression checks, and anti-gaming checks form a mandatory hard gate. Failing any hard-gate check immediately yields `0.0`—preventing broken, inaccurate, or non-convergent solutions from farming partial scores or claiming invalid performance gains.

### Mode A — Gated Roofline Continuous Scoring (Performance, Kernel & Memory Tasks)

Use Mode A for GPU kernels, quantization, memory/KV-cache optimization, communication throughput, and serving latency tasks:

1. **Hard gate (`0.0` on failure):** Verify exact functional correctness, numerical accuracy tolerances (e.g., `rtol`/`atol` against high-precision reference across edge shapes), zero regressions, and anti-gaming invariants.
2. **Hardened baseline (`0.0` floor):** Bake trivial first-order optimizations into the pinned baseline so boilerplate changes do not inflate scores.
3. **Roofline / expert ceiling (`1.0` ceiling):** Map the measured metric (speedup, achieved bandwidth/FLOPS fraction, or memory reduction) monotonically between the hardened baseline (`0.0`) and an analytical hardware roofline or strong expert ceiling (`1.0`), clamped to `[0.0, 1.0]`.
4. **Mid-band reference Oracle (`0.50–0.70`):** The reference `oracle.patch` intentionally targets a mid-band positive score (for example, `0.55–0.65`, **not** pinned to `1.0`) so tasks retain long-term headroom as frontier models discover stronger optimizations.
5. **Manifest contract:** Declare `"reward_type": "float"`, `"oracle_expected_reward"` (finite float in `(0.0, 1.0]`), and optional `"oracle_reward_tolerance"` (finite float with `0.0 <= oracle_reward_tolerance < oracle_expected_reward`, preventing `base = 0.0` from passing `oracle`) in `validation/ci-cases.json`:
   ```json
   {
     "schema_version": "ai_infra_bench_validation_cases.v2",
     "reward_type": "float",
     "oracle_expected_reward": 0.6,
     "oracle_reward_tolerance": 0.08,
     "cases": [...]
   }
   ```

### Mode B — Hard-Gated Weighted Executable Milestone Rubric (Complex Multi-Module Engineering Tasks)

Use Mode B for multi-module compiler, distributed training/RL, KV-cache lifecycle, and serving-engine engineering tasks:

1. **Hard gate (`0.0` on failure):** Verify clean build/import, zero regressions on existing behavior, and anti-gaming invariants.
2. **Orthogonal weighted milestones (`sum = 1.0`):** Decompose end-to-end verification into **3–5 orthogonal deterministic executable milestones** whose positive weights sum to `1.0` (for example: core functional contract `0.35`, cross-module/concurrency invariant `0.30`, fault recovery & edge cases `0.20`, resource/overhead invariant `0.15`).
3. **Atomic dual publishing with rubric breakdown:** Use `templates/harbor-task/float_reward.py` (`write_float_reward_atomic(reward_txt, score, rubric=milestones)`) to atomically publish mode-`0644` files:
   - `reward.txt`: `repr(score)\n`
   - `rubric.json`: structured `{"reward": score, "rubric": {"core_contract": 0.35, ...}}\n` (written before `reward.json`)
   - `reward.json`: Harbor 0.22/0.28-compatible flat numeric dictionary `{"reward": score, "rubric.core_contract": 0.35, ...}\n` (replaced last so Harbor never observes a stale text or rubric file alongside a new `reward.json`).

### Dual Leaderboard Reporting

To keep continuous `[0, 1]` tasks and binary `0/1` tasks directly comparable across suites:

- **Mean Score (`[0, 1]` with 95% Bootstrap CI):** Primary aggregate metric capturing both full solves and hard-gated partial/roofline progress. `tools/eval_receipt.py summarize` outputs `mean_score` and `mean_score_bootstrap_ci_95` directly, and `website/scripts/leaderboard-statistics.mjs` provides parity helpers (`continuousScoreStatistics`, `bootstrapMeanCi95`) ready for continuous-rubric leaderboard views as tasks adopt `reward_type: "float"`.
- **Full-Solve Rate (`0–100%`):** Fraction of trials reaching `reward >= full_solve_threshold` (default `1.0`, configurable via `--full-solve-threshold` in `tools/eval_receipt.py summarize` or `fullSolveThreshold` in `continuousScoreStatistics`), reported alongside Wilson 95% CI.
- **Seamless coexistence:** For strict binary `0/1` tasks with `--full-solve-threshold 1.0`, `mean_score` (6 decimals) agrees with `full_solve_rate / 100` (2 decimals) up to display rounding.

---

## Part 3: Migration & Retrofit Policy

- **Binary `0/1` is a permanent first-class track (not deprecated):** Omitting `reward_type` (or setting `"reward_type": "binary"`) in `validation/ci-cases.json` remains the standard, permanent contract for exact-correctness and indivisible-invariant tasks across L1–L5.
- **Targeted Mode A / Mode B adoption:** Selected performance, kernel, memory, and complex multi-stage L1–L5 tasks adopt Mode A (Roofline) or Mode B (Weighted Executable Milestones) deterministic rubrics wherever continuous or milestone resolution adds clear diagnostic value, with full re-validation of `base`, `oracle`, `alt-*`, and `neg-*` controls.
- **Frozen suites:** Retired saturated tasks and legacy `agent_harness` tasks remain frozen on their existing binary contracts to preserve historical comparability.
