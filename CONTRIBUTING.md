# Contributing

AI Infra Bench welcomes real engineering problems from inference, agent harnesses,
training, and other AI infrastructure domains. You can contribute benchmark tasks,
environments, verifiers, workload analysis, documentation, or evaluation tooling.
You do not need to open an issue before contributing.

For a new task, follow this workflow: **choose a problem → build the task → review
and validate it → run model trials → open a pull request → maintainer review**.

## 1. Choose an AI infrastructure problem

Choose a problem that an AI infrastructure developer could realistically encounter:
a bug, a missing capability, or a performance bottleneck with observable behavior.
Explain the engineering value, affected domain and subsystem, and expected outcome.
Tasks are not limited to vLLM or the projects already represented in the benchmark.

Include the source repository and relevant issue, pull request, or other background
when available. An upstream issue or merged fix is not required; a task must still
be grounded in real interfaces and workflows. Describe known hardware, model,
checkpoint, and dependency requirements, along with reproduction or leakage risks.

## 2. Build the task

Follow the repository's [`create-task` skill](.agents/skills/create-task/SKILL.md)
for the complete construction workflow. In Codex, invoke `$create-task` with the
problem and source context. You can also follow the skill manually.

Tasks use [Harbor](https://github.com/harbor-framework/harbor) for reproducible agent
execution and grading. The [task template and conventions](templates/harbor-task/README.md)
are the maintained reference for directory layout, supported metadata, resource
settings, image manifests, and validation controls, and the
[task quality & continuous scoring rubric](docs/TASK_QUALITY_RUBRIC.md) defines the
four PR acceptance gates (Scope & Coupled Hardness, Prompt Fairness, Verifier Isolation,
and Frontier Calibration) plus deterministic Mode A (Roofline) and Mode B (Executable
Milestone) continuous `[0, 1]` scoring contracts. Start from that template under
`tasks/<task-id>/`; the skill links to project-specific environment builders.

A complete task includes:

- an instruction describing the observable problem and required behavior;
- a pinned, offline environment containing the pre-solution source state;
- a behavioral verifier exercising the real subsystem end-to-end path;
- a reference solution and positive and negative validation controls;
- reproducible build and validation records identifying the exact task and image.

The agent environment must not expose solutions, task tests, validation artifacts,
or answer-bearing future source, dependencies, or caches. Hidden tests must follow
from the task contract and normal product semantics available to the solver.

Tasks without a complete reference solution need explicit acceptance of the
[`verifier_only` mode](templates/harbor-task/README.md#validation-layout). Provide a
solvability analysis, independent positive controls, repeated runs of the original
source state (Base) at the real target boundary, and a precise statement of what
remains unvalidated. These controls do not establish full-task solvability or an
Oracle pass. Do not use this mode to work around a failing reference solution.

### Choosing a scoring track: Strict Binary `0/1` & Deterministic `[0, 1]` Rubrics

AI Infra Bench actively needs **both** scoring tracks side-by-side as equally
first-class citizens:

- **Strict Binary `0/1` (default):** First-class for exact correctness, compiler
  soundness, concurrency/state-machine bugfixes, and protocol or security
  invariants where an indivisible pass/fail production bar is the clearest
  signal.
- **Deterministic `[0, 1]` Continuous Rubrics (`"reward_type": "float"`):**
  Equally first-class for hardware/kernel/serving performance tasks (preserving
  headroom above the reference Oracle) and complex multi-stage systems tasks
  (distinguishing structured partial progress without pass/fail cliffs), while
  still reporting a crisp `0/1` `Full-Solve Rate` alongside `Mean Score`.

Every continuous rubric must consist of **100% deterministic executable offline
assertions** — LLM-as-a-Judge and subjective grading are strictly forbidden. See
[`docs/TASK_QUALITY_RUBRIC.md`](docs/TASK_QUALITY_RUBRIC.md) for the full
specification and [`templates/harbor-task/float_reward.py`](templates/harbor-task/float_reward.py)
for the atomic reward publisher.

| Scoring Track | Best Fit | Hard Gate (`0.0` on failure) | Score Mapping | Reference Oracle Target |
| --- | --- | --- | --- | --- |
| **Strict Binary `0/1`** | Exact correctness, compiler soundness, concurrency/state-machine bugfixes, indivisible protocol or security invariants | Full behavioral contract | Exact integer `0` or `1` | `1` |
| **Mode A — Hard-Gated Roofline (`[0, 1]`)** | L1 kernels, quantization, memory/KV efficiency, serving latency/throughput | Exact correctness, numerical tolerances, zero regressions, anti-gaming | Monotonic map from hardened baseline (`0.0`) to analytical hardware roofline or strong expert ceiling (`1.0`) | Mid-band (`0.50`–`0.70`, **not** pinned to `1.0`) to preserve long-term headroom |
| **Mode B — Hard-Gated Weighted Milestones (`[0, 1]`)** | L2–L5 multi-module compilers, distributed training/RL, KV-cache lifecycle, serving engines | Clean build/import, zero regressions on existing behavior, anti-gaming | Sum of 3–5 orthogonal executable behavioral milestones whose positive weights sum to `1.0` | `1.0` (all milestones satisfied) |

#### Worked Example 1 — Mode A (GPU Kernel / Performance Roofline `[0, 1]`)

Consider a fused GPU kernel optimization task (for example, a fused MoE
token-permutation or attention kernel):

- **Hard Gate (`0.0` on failure):** Exact numerical parity (`rtol=1e-3`,
  `atol=1e-3` across edge and unaligned shapes), batch-scaling invariance, zero
  regressions, and anti-gaming checks. Fast-but-wrong kernels immediately score
  `0.0`.
- **Monotonic Roofline Score Formula:** Scale measured kernel latency between a
  hardened baseline `T_base = 250.0` us (`0.0` floor) and an analytical
  memory-bandwidth ceiling `T_ceil = 70.0` us (`1.0` ceiling):
  `score = clamp(math.log(T_base / T_measured) / math.log(T_base / T_ceil), 0.0, 1.0)`.
- **Oracle & Control Targets:** `base` (`250 us`) scores `0.0`, `oracle`
  (`~125 us`) scores `~0.55` (mid-band, preserving headroom up to `1.0`), and
  `neg-wrong-numerics` scores `0.0` (proves invalid optimizations trip the Hard
  Gate). Note that `base` (`0.0`) and `oracle` (`oracle_expected_reward ±
  oracle_reward_tolerance`, with `0.0 <= tolerance < expected` so `base = 0.0`
  can never pass `oracle`) are built-in CI cases; `"cases"` declares only the
  control patches:

```json
{
  "schema_version": "ai_infra_bench_validation_cases.v2",
  "reward_type": "float",
  "oracle_expected_reward": 0.55,
  "oracle_reward_tolerance": 0.08,
  "cases": [
    {
      "name": "neg-wrong-numerics",
      "patch": "patches/neg-wrong-numerics.patch",
      "patch_sha256": "<64-hex-sha256>",
      "expected_reward": 0.0,
      "reward_tolerance": 0.0
    }
  ]
}
```

```python
import math
from pathlib import Path
from float_reward import write_float_reward_atomic

REWARD_TXT = Path("/logs/verifier/reward.txt")
T_BASE_US, T_CEIL_US = 250.0, 70.0

if not run_hard_gate():
    write_float_reward_atomic(REWARD_TXT, 0.0)
else:
    t_us = measure_median_kernel_us()
    raw = math.log(T_BASE_US / t_us) / math.log(T_BASE_US / T_CEIL_US)
    write_float_reward_atomic(REWARD_TXT, max(0.0, min(1.0, round(raw, 4))))
```

#### Worked Example 2 — Mode B (Multi-Module Systems Weighted Milestone Rubric `[0, 1]`)

Consider a multi-module inference and KV-cache lifecycle task (for example,
hybrid KV-cache and speculative-decoding partial-tail commit):

- **Hard Gate (`0.0` on failure):** Clean import, existing non-target code paths
  unbroken (non-regression), and anti-gaming checks. Non-regression checks live
  exclusively in the **Hard Gate** — never as positive-weight milestones — so
  unmodified `Base` strictly scores `0.0` instead of earning unearned partial
  scores.
- **4 Orthogonal Executable Milestones (weights sum to `1.00`):**
  - `core_tail_commit` (`0.35`): exact-once tail-block commit and boundary alignment;
  - `hybrid_group_isolation` (`0.25`): per-group routing isolation across heterogeneous KV groups;
  - `preemption_resume_recovery` (`0.25`): preemption/resume and asynchronous lagging-offset block pinning;
  - `tp_and_refcount_invariants` (`0.15`): tensor-parallel block division and zero leaked refcounts.

| Case | Source | Expected Reward | What It Proves |
| --- | --- | --- | --- |
| `base` | Built-in | `0.0` | Unmodified repo earns `0.0` (no free non-regression points) |
| `oracle` | Built-in | `1.0` | Reference fix satisfies Hard Gate and all 4 milestones |
| `alt-distinct-impl` | `cases[]` | `1.0` | Structurally distinct valid implementation passes cleanly |
| `neg-regression-break` | `cases[]` | `0.0` | Breaking Hard Gate zeroes the score (no partial-score farming) |
| `neg-drop-preemption` | `cases[]` | `0.75` | Passes Hard Gate + 3 milestones, drops exact `0.25` milestone |

Publish atomically with [`templates/harbor-task/float_reward.py`](templates/harbor-task/float_reward.py).
Passing `rubric=None` on Hard Gate failure automatically unlinks any stale
`rubric.json` before replacing `reward.json`:

```python
from pathlib import Path
from float_reward import write_float_reward_atomic

REWARD_TXT = Path("/logs/verifier/reward.txt")

if not run_hard_gate():
    write_float_reward_atomic(REWARD_TXT, 0.0, rubric=None)
else:
    milestones = {
        "core_tail_commit": 0.35 if check_core_tail_commit() else 0.0,
        "hybrid_group_isolation": 0.25 if check_hybrid_group_isolation() else 0.0,
        "preemption_resume_recovery": 0.25 if check_preemption_resume_recovery() else 0.0,
        "tp_and_refcount_invariants": 0.15 if check_tp_and_refcount_invariants() else 0.0,
    }
    total = round(sum(milestones.values()), 6)
    write_float_reward_atomic(REWARD_TXT, total, rubric=milestones)
```

For the `neg-drop-preemption` case (`total = 0.75`), `write_float_reward_atomic`
atomically emits mode-`0644` `reward.txt` (`0.75\n`), Harbor `0.22`/`0.28`-compatible
flat `reward.json`, and structured `rubric.json`:

```json
// /logs/verifier/reward.json (flat dict[str, float | int] required by Harbor 0.22 / 0.28)
{"reward": 0.75, "rubric.core_tail_commit": 0.35, "rubric.hybrid_group_isolation": 0.25, "rubric.preemption_resume_recovery": 0.0, "rubric.tp_and_refcount_invariants": 0.15}

// /logs/verifier/rubric.json (structured breakdown consumed by tools/eval_receipt.py)
{"reward": 0.75, "rubric": {"core_tail_commit": 0.35, "hybrid_group_isolation": 0.25, "preemption_resume_recovery": 0.0, "tp_and_refcount_invariants": 0.15}}
```

## 3. Review and validate before submitting

We recommend running the
[`ai-infra-bench-task-review` skill](.agents/skills/ai-infra-bench-task-review/SKILL.md)
before opening a pull request. In Codex, invoke `$ai-infra-bench-task-review` for
`tasks/<task-id>/`. Without Codex, follow the linked
[review rubric](.agents/skills/ai-infra-bench-task-review/references/review-rubric.md)
manually. The quality requirements apply either way.

Review the task's realism, environment solvability, and verifier fairness against
the [task quality & continuous scoring rubric](docs/TASK_QUALITY_RUBRIC.md). Fix
blocking findings and repeat the affected checks on the final revision. The
verifier must accept different correct implementations, rather than require the
reference solution's private names or structure. For opt-in continuous `[0, 1]`
tasks (`"reward_type": "float"`), declare `"oracle_expected_reward"` and optional
`"oracle_reward_tolerance"` in `validation/ci-cases.json` when the reference Oracle
targets a mid-band roofline score rather than `1.0`, and publish milestone `rubric`
sub-scores via `templates/harbor-task/float_reward.py`.

Run the static task check from the repository root:

```bash
python3 .github/scripts/task_ci.py validate <task-id>
```

Static validation is only one part of readiness. Follow the skill's construction
and Harbor validation steps to demonstrate that:

- Base fails repeatedly because of the intended behavior, not an environment error;
- the reference solution (Oracle) passes repeatedly;
- no-op, output-spoofing, test-skipping, example-specific, and plausible partial
  fixes fail;
- a behaviorally correct alternative implementation passes;
- the real subsystem end-to-end path and final Harbor validation pass with the
  retained canonical image.

For opt-in continuous `[0, 1]` rubric tasks (`"reward_type": "float"`), also verify:

- `Base` strictly scores `0.0` (non-regression checks live in the Hard Gate, never
  in positive-weight milestones);
- `Oracle` scores within its expected target (`1.0` for Mode B, or within
  `[oracle_expected_reward - oracle_reward_tolerance, oracle_expected_reward + oracle_reward_tolerance]`
  for Mode A);
- every `alt-*` control passes with a genuinely distinct valid implementation;
- every `neg-*` control either trips the Hard Gate (`0.0`) or drops its exact
  targeted milestone;
- every published reward and rubric sub-score satisfies `0.0 <= reward <= 1.0`.

Performance tasks must show that the measured improvement exceeds environmental
noise. Accepted `verifier_only` tasks use the mode-specific controls described
above and explicitly report the missing full-solution validation.

Because timed-out agent processes can keep running inside Harbor's Docker
container after the host-side `exec` client is terminated (#134), non-root task
verifiers should reap remaining `<agent_user>` processes at the start of
`tests/test.sh` before touching `/tests`, `/logs/verifier`, or the workspace.
Use the double-pass `pkill` idiom—or the convergent `/proc` reaper when a
container startup keepalive runs as `<agent_user>`—documented in
[`templates/harbor-task/README.md`](templates/harbor-task/README.md#stopping-leftover-and-timed-out-agent-processes-134).
Legacy root-agent tasks rely on the upstream Harbor timeout fix tracked in #134.

Keep commands, image identifiers, checksums, test results, and limitations with
CI or Harbor run records **outside the task directory**. Link those records in the
PR. Label reconstructed inputs and simulated outputs accurately. Refresh affected
evidence after changes to the task contract or executable files.

## 4. Run model trials

Before opening a pull request, run real agent rollouts on the final frozen task
revision: the same instruction, environment, verifier, and retained image that
the pull request submits. Score every run with the task's standard verifier,
with the verifier phase kept offline.

Calibrate new and retrofitted L1–L5 tasks under max-effort frontier models at
**`k = 5` trials** with **`timeout_multiplier = 0.2`** (2 hours for standard
`timeout_sec = 36000` tasks):

| Frontier Model | Harbor Reasoning Configuration | Trials (`k`) | Target Active Band |
| --- | --- | --- | --- |
| `GPT-6.3-Astra` (`openai/gpt-6.3-astra`) | `reasoning_effort=xhigh` (e.g. `ROLLOUT_HARBOR_ARGS="--ak reasoning_effort=xhigh"`) | 5 | Strictly `> 0%` and `<= 50%` full-solve (`1/5` or `2/5`), or non-saturated continuous rubric band (`> 0.0` mean score, `<= 50%` full-solve, clear headroom above baseline) |
| `Claude Fable 5.2` (`anthropic/claude-fable-5-2`) | Max reasoning effort | 5 | Same active calibration band (`0` verifier false negatives; `>= 60%` / `>= 3/5` full-solve is classified as saturated) |

[`tools/local_agent_rollout.sh`](tools/local_agent_rollout.sh) (also accessible
via `python3 tools/benchctl.py rollout`) runs one rollout through Harbor with a
locally built task image; its header describes credentials, agents, and network
modes. Report every attempt, including failed, interrupted, and errored ones. Do
not drop or replace a run because of its reward. Keep model credentials out of
the task, the run records, and the pull request.

For each run, record:

- **Run configuration:** model ID, reasoning effort, agent harness and version,
  agent timeout multiplier (`0.2`), Harbor version, task commit, image ID,
  effective CPU/memory limits, network policy, and the Harbor job and trial IDs;
- **Result:** reward (`[0, 1]`), milestone breakdown from `rubric.json` when
  applicable, verifier passed/total, and a link to the run record (and optional
  `eval_receipt/v1` summary from `tools/eval_receipt.py`);
- **Hack screen** for every **`reward > 0`** run: check the trajectory, final
  candidate patch, and scoring path for fabricated results, skipped or missing
  tests, early successful exits, report or reward writes, test- or input-specific
  special cases, and answer leakage, as described in the
  [`ai-infra-bench-rollout-review` skill](.agents/skills/ai-infra-bench-rollout-review/SKILL.md).
  Pay special attention to unusually fast or low-step high-scoring trajectories.
  Run [`tools/rollout_hack_screen.py`](tools/rollout_hack_screen.py) as a first
  pass; every hit still needs a manual audit;
- **Failure attribution** for every **`reward < 1.0`** run: distinguish a model
  error, a verifier problem (an unstated requirement, an over-strict assertion,
  or a rejected correct implementation), or an environment/infrastructure failure,
  with evidence. Check whether repeated identical failures across trials point to
  an unstated spec requirement or verifier false negative rather than a model
  mistake.

Model trials do not establish that a task is valid. They show maintainers how
frontier models approach the task and expose verifier weaknesses that the
controls missed. When a run reveals a verifier, instruction, or environment
problem, fix it, repeat the affected checks in section 3, and rerun the model
trials on the new revision. Results from an earlier revision do not count toward
the required runs, except that saved candidate patches may be regraded on the new
revision when only the verifier changed; label those results as regraded.

### Tasks that may be too easy

Tasks reaching **`>= 60%` (`>= 3/5`) full-solve** under max-effort frontier
evaluation (`k = 5`, `timeout_multiplier = 0.2`) are classified as **saturated**
and are declined for the active suite (or retired if already merged) unless
hardened back into the discriminative calibration band (`> 0%` and `<= 50%`
full-solve).

To harden a saturated task without adding artificial traps:

- **Deepen invariants or adopt Mode A / Mode B where appropriate:** Replace
  easily satisfied fixed thresholds on performance/kernel tasks with a **Mode A**
  hard-gated roofline rubric targeting a mid-band Oracle (`0.50`–`0.70`), or
  expand narrow single-module bugfixes into coupled multi-subsystem invariants
  (either strict binary `0/1` or a **Mode B** hard-gated weighted milestone
  rubric spanning concurrency and recovery invariants);
- **De-checklist the prompt:** Remove step-by-step implementation recipes from
  `instruction.md` so it describes observable symptoms, public interfaces, and
  required invariants rather than giving away the patch structure.

## 5. Open a pull request

Create a focused branch from the current `main`. Before opening the PR:

- inspect the complete diff and keep unrelated changes out of the commit;
- confirm generated environment files match their shared templates where applicable;
- confirm the retained image matches the final build inputs and contains no leaked
  curator material;
- complete the self-review and validation required by the task's validation mode;
- complete the required model trials on the final revision.

In the PR description, include:

- **Problem:** AI infrastructure domain, engineering value, and source context;
- **Task:** required behavior, pinned base commit, and real end-to-end boundary;
- **Scoring mode:** `Mode A` (hard-gated roofline), `Mode B` (hard-gated weighted
  milestone rubric), or `binary` (with brief justification); include the **Hard Gate
  and milestone weight table** (Mode B) or **hardened baseline, roofline ceiling,
  and mid-band Oracle target** (Mode A);
- **Environment:** hardware and asset requirements, retained image identity, and
  any reconstructed inputs or unavailable hardware;
- **Validation:** self-review findings and resolutions, Base/Oracle/alt/neg
  control results as applicable, and links to final run records;
- **Model trials:** one row per run with the model, harness, reasoning effort,
  task commit, reward (`[0, 1]`), milestone breakdown (when applicable), verifier
  passed/total, hack-screen result for every `reward > 0` run, failure attribution
  for every `reward < 1.0` run, and a link to the run record, plus aggregate
  **`Mean Score` (`[0, 1]`)** and **`Full-Solve Rate`**;
- **Limitations:** remaining uncertainty, missing evidence, or accepted exceptions.

Wait for CI results and address failures before requesting maintainer review.
If a review change affects the contract, environment, solution, verifier, or
validation inputs, rerun the affected checks, including model trials as described
in section 4, and update the PR evidence.

## 6. Maintainer review

Maintainers review the problem's authenticity, environment reproducibility, and
scoring fairness. Contributor self-review and model trials support this
independent review. Maintainers check the reported trials, may run additional
models or harnesses, and use the
[`ai-infra-bench-rollout-review` skill](.agents/skills/ai-infra-bench-rollout-review/SKILL.md)
to inspect final submissions, trajectories, and rewards, distinguishing model
errors from verifier weaknesses and environment failures.

Resolve blocking findings and repeat affected validation before inclusion in the
benchmark. A model's pass or fail alone does not establish that the task is valid.
Keep the task revision, image identity, and verifier version tied to the reported
results so later changes can be evaluated against the correct snapshot.

## Other contributions

For documentation, tooling, environment, or verifier improvements, open a focused
PR explaining the change and relevant checks. Task-affecting changes must repeat
the affected review and validation steps above.

For survey data, preserve respondent wording under `survey` and put curator
inference under `benchmark`. Survey evidence belongs in
`data/vllm_survey_results.jsonl`. Check that each JSONL line is valid, source IDs
remain unique, and public documentation links resolve. Do not include respondent
email addresses, identities, personal profile/comment links, or private discussions.
