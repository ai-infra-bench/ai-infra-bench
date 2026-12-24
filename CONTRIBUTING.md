# Contributing

AI Infra Bench welcomes real engineering problems across the AI infrastructure
stack, focusing on the L1–L5 core AI system layers alongside existing supported
domains. You can contribute benchmark tasks, environments, verifiers, workload
analysis, documentation, or evaluation tooling. You do not need to open an issue
before contributing.

For a new task, follow this workflow: **choose a problem → build the task → review
and validate it → run model trials → open a pull request → maintainer review**.

## 1. Choose an AI infrastructure problem

Choose a problem that an AI infrastructure developer could realistically encounter:
a bug, a missing capability, or a performance bottleneck with observable behavior.
Explain the engineering value, affected domain and subsystem, and expected outcome.
Tasks are not limited to vLLM or the projects already represented in the benchmark.

New task proposals focus on the
[L1–L5 Core AI System Stack](docs/SECONDARY_DEV_GUIDE.md#l1l5-core-ai-system-stack)
(kernels, quantization, and numerics; AI compilers and graph runtimes;
communication, KV, and storage; distributed training and post-training/RL; and
inference and serving). Local C++/CPU inference engines such as `llama.cpp` are
welcome alongside GPU-backed L1–L5 workloads. Existing `agent_harness` tasks remain
supported for backward compatibility rather than serving as the primary expansion
target.

Prefer problems grounded in real **coupled engineering constraints**—such as
multi-module state consistency, concurrency or distributed coordination, or
hardware, memory, and throughput bounds paired with numerical correctness—rather
than stacking loosely coupled small items or adding artificial obstacles onto an
easy patch.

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
settings, image manifests, and validation controls. Start from that template under
`tasks/<task-id>/`; the skill links to project-specific environment builders.

A complete task includes:

- an instruction describing the observable problem and required behavior;
- a pinned, offline environment containing the pre-solution source state;
- a behavioral verifier exercising the real subsystem end-to-end path;
- a reference solution and positive and negative validation controls;
- reproducible build and validation records identifying the exact task and image.

Write `instruction.md` to be natural, symptom-driven, and invariant-driven. Keep
the offline environment completely self-contained with all pinned sources,
dependencies, and local fixtures, but avoid turning `instruction.md` into an
exhaustive step-by-step implementation checklist or enumerating internal files,
private symbols, and sub-steps that an engineer would diagnose from the codebase.

The agent environment must not expose solutions, task tests, validation artifacts,
or answer-bearing future source, dependencies, or caches. Hidden tests must follow
from the task contract and normal product semantics available to the solver.

Tasks without a complete reference solution need explicit acceptance of the
[`verifier_only` mode](templates/harbor-task/README.md#validation-layout). Provide a
solvability analysis, independent positive controls, repeated runs of the original
source state (Base) at the real target boundary, and a precise statement of what
remains unvalidated. These controls do not establish full-task solvability or an
Oracle pass. Do not use this mode to work around a failing reference solution.

## 3. Review and validate before submitting

We recommend running the
[`ai-infra-bench-task-review` skill](.agents/skills/ai-infra-bench-task-review/SKILL.md)
before opening a pull request. In Codex, invoke `$ai-infra-bench-task-review` for
`tasks/<task-id>/`. Without Codex, follow the linked
[review rubric](.agents/skills/ai-infra-bench-task-review/references/review-rubric.md)
manually. The quality requirements apply either way.

Review the task's realism, environment solvability, and verifier fairness. Fix
blocking findings and repeat the affected checks on the final revision. The
verifier must accept different correct implementations, rather than require the
reference solution's private names or structure.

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
revision: the same instruction, environment, verifier, and retained image that the
pull request submits. Score every run with the task's standard verifier, with the
verifier phase kept offline.

Run at least **4 trials total across at least 2 current frontier model families**
at `high` reasoning effort before merge:

| Model family | Primary reference model (`high` reasoning effort) | Runs per task |
| --- | --- | --- |
| OpenAI current frontier | `openai/gpt-6.3-astra` | At least 2 (required) |
| Anthropic current frontier | `anthropic/claude-fable-5-2` | At least 2 (required) |
| Google current frontier | `google/gemini-4-carbon` | At least 2 (optional, recommended for additional cross-family signal) |

This requirement is anchored to **current frontier model families** rather than a
frozen point-in-time checkpoint; update to newer primary frontier releases within
each family as models advance. Newer or sibling frontier checkpoints within the
same family (such as `openai/gpt-6.2-sol` or `anthropic/claude-opus-5-5`) may be
used as substitutes only when explicitly disclosed and justified in the pull
request, keeping capability tiers unambiguous. Always report `reasoning_effort`
explicitly for every run, and do not substitute lower effort levels for `high`
without explicit disclosure and justification in the pull request.

**Draft PR vs. merge readiness:** Completing at least 4 runs across at least 2
current frontier families is required before merge. Contributors who only have
local access to one frontier model family may open a **Draft PR** once CI controls
are green and single-family frontier trials (at least 2 runs at `high` reasoning
effort) are attached, then request experimental API access or maintainer-run
cross-family evaluation to complete the full requirement prior to merge.

**Transition and in-flight submissions:** Going forward, contributors should run
trials on the latest primary frontier models whenever possible (for example,
`openai/gpt-6.3-astra` and `anthropic/claude-fable-5-2` at `high` reasoning
effort). In-flight pull requests and previously submitted tasks that were already
evaluated on earlier frontier checkpoints (such as `openai/gpt-6.1-sol` or
`anthropic/claude-opus-5-5`) will not be automatically rejected or dropped;
maintainers will run a unified full-corpus frontier rollout sweep before making
final benchmark-inclusion or archival cuts.

[`tools/local_agent_rollout.sh`](tools/local_agent_rollout.sh) runs one rollout
through Harbor with a locally built task image; its header describes credentials,
agents, and network modes. Report every attempt, including failed, interrupted,
and errored ones. Do not drop or replace a run because of its reward. Keep model
credentials out of the task, the run records, and the pull request, and link a
secret-scanned external trial archive (for example, a fork Release or external
artifact bundle—never committed under `runs/`, `trajectories/`, or `*.zip`).

For each run, record:

- **Run configuration:** model ID, `reasoning_effort`, agent harness and version,
  agent timeout multiplier, Harbor version, task commit, image ID, effective
  CPU/memory limits, network policy, and the Harbor job and trial IDs;
- **Result:** reward and verifier passed/total, with a link to the secret-scanned
  external trial archive;
- **Hack screen** for every reward-1 run: check the trajectory, final submission,
  and scoring path for fabricated results, skipped or missing tests, early
  successful exits, report or reward writes, test- or input-specific special
  cases, and answer leakage, as described in the
  [`ai-infra-bench-rollout-review` skill](.agents/skills/ai-infra-bench-rollout-review/SKILL.md).
  [`tools/rollout_hack_screen.py`](tools/rollout_hack_screen.py) (#134) automates
  a first pass across rollouts; every hit still needs manual review;
- **Failure attribution** for every reward-0 run: a model error, a verifier
  problem (an unstated requirement, an over-strict assertion, or a rejected
  correct answer), or an environment or infrastructure failure, with the evidence
  for that conclusion.

Before opening a pull request, we recommend a **trajectory cross-review**—inspecting
the full rollout trajectories alongside `instruction.md`, the verifier, and the
candidate submissions—to catch subtle verifier loopholes, unintended shortcuts, or
underspecified contracts before maintainer review.

Model trials do not establish that a task is valid. They show maintainers how
frontier models approach the task and expose verifier weaknesses that the
controls missed. When a run reveals a verifier, instruction, or environment
problem, fix it, repeat the affected checks in section 3, and rerun the model
trials on the new revision. Results from an earlier revision do not count toward
the required runs, except that saved submissions may be regraded on the new
revision when only the verifier changed; label those results as regraded.

### Difficulty and solvability target

- **Target pass rate (`>0%` and `<=50%`):** On the final frozen revision, new
  submissions should aim for a frontier pass rate strictly above `0%` and at most
  `50%` (`>0%` and `<=50%`), calibrated toward roughly 1–4 passes out of 8
  rollouts in cloud multi-model screening. This range serves as the calibration
  target for new submissions and final benchmark selection after full multi-model
  evaluation, rather than an abrupt drop rule on prior or in-flight contributions.
- **Triaging 4-run (`N=4`) PR results:**
  - **`4/4`:** Strong saturation signal for a new submission—rather than bolting
    artificial obstacles onto an easy patch, prefer choosing a deeper problem
    with naturally coupled engineering constraints (final inclusion decisions are
    made after unified multi-model screening).
  - **`3/4`:** Borderline—maintainers may request prompt-leakage tightening or
    additional rollouts before deciding.
  - **`0/4`:** Reviewable when backed by a passing Oracle, an independent
    alternative implementation, and clear per-run failure attribution confirming
    genuine solvability rather than underspecified contracts, environment defects,
    or verifier bugs (subject to final 8-rollout confirmation).
- **Legacy task archival:** Following unified full-corpus frontier evaluation,
  previously merged tasks that saturate as frontier models improve are retired
  transparently into an archive—preserving attribution and commit history—rather
  than silently deleted.

## 5. Open a pull request

Create a focused branch from the current `main`. Before submitting:

- inspect the complete diff and keep unrelated changes out of the commit;
- confirm generated environment files match their shared templates where applicable;
- confirm the retained image matches the final build inputs and contains no leaked
  curator material;
- complete the self-review and validation required by the task's validation mode;
- complete the required model trials in section 4 on the final revision (or open a
  Draft PR with at least 2 single-family frontier runs when requesting cross-family
  evaluation before merge).

In the PR description, include:

- **Problem:** AI infrastructure domain, engineering value, and source context;
- **Task:** required behavior, pinned base commit, and real end-to-end boundary;
- **Environment:** hardware and asset requirements, retained image identity, and
  any reconstructed inputs or unavailable hardware;
- **Validation:** self-review findings and resolutions, Base/Oracle/control results
  as applicable, and links to final run records;
- **Model trials:** one row per run with the model, harness, `reasoning_effort`,
  task commit, reward, verifier passed/total, hack-screen result for reward 1,
  failure attribution for reward 0, and a link to the secret-scanned external trial
  archive. Summarize the aggregate pass rate against the `>0%` and `<=50%`
  difficulty and solvability target in section 4 (including failure attribution if
  `0%` and trajectory cross-review notes);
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
