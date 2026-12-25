# Harbor Task Template

Copy this directory to `tasks/<task-id>/` when materializing a validated task.

Set `[task].version` to `"1.0.0"` for the initial release and omit `authors`.
Use a concise, single-sentence `description` of the observable problem or
requested outcome; avoid revealing the diagnosis or reference implementation.
Set `[agent].timeout_sec = 36000` (10 hours) for the benchmark agent budget.
Start `keywords` with a project registered in `.github/projects.json` and add at most three
topic keywords based on the instruction and reference solution, when available.
Do not use CPU/GPU tags, including compound tags such as `gpu-worker`. Use
keywords for subsystem and topic labels instead of a separate `subsystems` field.
CI (`.github/scripts/task_ci.py`) and the website (`website/scripts/generate-task-data.mjs`) both validate the leading keyword
against the registry.

Keep only `domain`, `task_type`, `base_commit`, and `dependency_cutoff` in
`[metadata]`, in that order. Require an explicit `domain`: `inference`,
`training`, or `agent_harness`. The current 30-task vLLM corpus uses `inference`.
Domain describes the area of AI infrastructure work; `task_type` describes the
kind of change. Harbor 0.22 does not preserve custom fields in `[task]`.
Use `feature` for added
capabilities, `bugfix` for incorrect behavior
or stalled progress, and `performance` for latency, throughput, or memory-use
improvements. Classify by the requested outcome, even when the solution is a
refactor. Store optional runtime assets and dependency-cutoff exceptions in
`environment/build-config.json`, image identity in `environment/image-manifest.json`,
and any `validation_mode` override in `validation/ci-cases.json`.
Follow the [image manifest format](#image-manifest) below.

Declare hardware with Harbor's `[environment].gpus` and `gpu_types` fields.
All tasks declare `cpus = 8`, `memory_mb = 16384` (16 GiB), and
`storage_mb = 51200` (50 GiB).
CI invokes Harbor with `--cpus limit --memory limit` so the declared CPU and
memory values become container limits. CPU task CI additionally uses
`--override-cpus 4` for standard GitHub-hosted runners; GPU CI and formal
benchmark runs keep the declared eight-CPU budget. Runner capacity must support the request;
these limits do not reserve physical cores or enforce Docker disk quotas.
CPU tasks set `gpus = 0` and omit `gpu_types`; GPU tasks set a positive GPU count
and `gpu_types = ["A100"]`. The current CI pool supports 1, 2, or 4 A100 GPUs.
Non-A100 accelerators (such as B200 or Ascend) can be validated locally with
`AI_INFRA_RUNNER_CLASSES_OVERLAY` without modifying `.github/runner-classes.json`;
see [Onboarding non-A100 accelerator runners](../../.github/GPU-RUNNERS.md#onboarding-non-a100-accelerator-runners-142).
Do not add `environment_profile`, `accelerator`, or a
top-level `topology` field; CI and the website derive hardware from the official
resource fields.

Include `environment/Dockerfile` and omit `environment.docker_image` from the
checked-in task config; CI injects the image it built or pulled into the run's
temporary config. Set `environment.build_timeout_sec = 10800` (3 hours) for
Harbor-managed environment build/start. This does not time-limit the separate
Docker build performed by CI before Harbor starts. Keep
`environment.network_mode = "no-network"` as the runtime baseline; omitting it
defaults to public network access, and agent/verifier overrides only apply
during their respective execution phases.

The included `task.toml` defines benchmark-specific metadata and Harbor resource requirements. Add:

```text
instruction.md
environment/Dockerfile
environment/lock/
solution/solve.sh
solution/oracle.patch
tests/test.sh
validation/ci-cases.json
validation/patches/
```

Follow the [validation layout](#validation-layout) below. Approved `verifier_only`
tasks omit the unavailable Oracle files.

Use Harbor's default shared verifier: omit `[verifier].environment_mode` and
do not define `[verifier.environment]`. Set `[verifier].timeout_sec = 7200`
(2 hours). The verifier runs in the agent's container and sees its filesystem
changes.
Task tests are supplied after the agent phase; they must not be baked into the
agent image. Shared verification is not a clean environment or automatic
protection against candidate code executed by the verifier.

Every task sets top-level `artifacts` to its complete `environment.workdir`,
including the checkout's Python, Rust, CUDA, build files, and new files. Harbor
collects this snapshot after the agent finishes and before verification, and
saves it under `<jobs_dir>/<job>/<trial>/artifacts/` with the source path mirrored
inside it. This preserves the agent's final submission even when the container
is deleted. It does not enable a separate verifier or capture later changes
made by the verification scripts.

CI sets `artifacts = []` only in its temporary task copies to avoid accumulating
full checkout snapshots. Task validation, image publication, and GPU smoke CI
do not upload artifacts. Formal evaluation configs retain complete snapshots
and the standard collector; GitHub Actions execution logs remain available.

Every task also has a self-contained `[[verifier.collect]]` hook with
`timeout_sec = 300`. It runs as the task's agent user, before tests are uploaded,
and writes these files to `/logs/artifacts/` for Harbor 0.22 to collect. They are
saved under `<trial>/artifacts/logs/artifacts/` on the host:

- `solution.patch`: binary-capable diff from the fixed `metadata.base_commit`,
  including agent commits and staged/unstaged tracked changes.
- `untracked-files.tar.gz` and `untracked-paths.bin`: untracked, non-ignored
  files and their NUL-delimited names, including spaces and newlines safely.
- `git-status.txt`, `base-commit.txt`, and `head-commit.txt`: collection context.
- `collection-status.txt`: `complete` after all outputs are published; `failed`
  on a handled error, or `incomplete` if collection is interrupted abruptly.

The patch plus untracked archive complements the full workspace snapshot;
ignored build outputs and Git metadata remain in that snapshot. Collection is
best-effort: missing Git objects, unreadable files, concurrent writes, or a
timeout can prevent a usable incremental archive. A complete status records
successful command execution, not an atomic snapshot of concurrent processes.

After changing a task's workdir, base commit, or agent user, synchronize its hook:

```bash
python3 tools/sync_collect_hooks.py
python3 tools/sync_collect_hooks.py --check
```

This embeds the collector in each task config; it does not depend on a host
script being installed in the agent container or on access to `/tests`.

Keep configs in reading order: top-level schema/artifacts, task identity,
metadata, environment, agent, verifier, then collection hooks. Environment
fields run from workdir/OS through resources,
network, and build timeout. Execution sections list user/network before timeout;
collection hooks list service/user/timeout before the command.

```bash
python3 tools/normalize_task_configs.py
python3 tools/normalize_task_configs.py --check
```

The normalizer preserves values, comments, and multiline commands, checks parsed
TOML equivalence before writing, and is idempotent. Hook synchronization also
applies this ordering.

After filling the task, run its shared static contract check:

```bash
python3 .github/scripts/task_ci.py validate <task-id>
```

The CLI, Skill audit, and CI use the same source-task validator. It checks the
TOML schema, allowed keys, identity, metadata, budgets, required files, non-empty
instructions, collector, ordering, and image/lock consistency. Keywords must
be trimmed and unique, and CPU/GPU words are rejected even when separated by
spaces or punctuation. Empty text and whole-value scaffolding placeholders
such as `<subsystem>`, `<description>`, and `TODO` are rejected; ordinary XML
fragments in real instructions remain valid.

Validation reports errors without rewriting files. Use the formatter and
collector commands above for explicit write-back. Runtime CI copies contain
image/resource overrides and are not source tasks to validate with this command.
The Skill's audit script additionally checks source syntax and supports image
and staged checks. Check saved JUnit reports with the task's own checker and the
arguments from `tests/test.sh`; see the [review procedure](../../.agents/skills/ai-infra-bench-task-review/references/review-rubric.md#14-validate-the-final-snapshot-through-the-formal-entrypoint).
Scenario quality, solution hints and verifier fairness still require semantic
review.

Reference-solution identifiers and held-out test details should remain in curator-only storage until the task is released. The agent environment must contain only the clean base state and offline dependencies.

## Validation layout

Keep only `ci-cases.json`, `patches/`, and optional reusable `tools/` under
`validation/`. Use schema `ai_infra_bench_validation_cases.v2`; each case records
its name, `patch` as `patches/<name>.patch`, `patch_sha256`, `expected_reward`, and
optional `apply_after` (`base` by default, or `oracle`). Preserve the declared
patch base when preparing or checking a control. The scorer does not consume
these control patches.

Control names must not be `base` or `oracle`, which are reserved for the built-in
cases. `expected_reward` must be the integer `0` or `1`; booleans are invalid.
Tasks using `verifier_only` must apply controls to Base and cannot declare
`apply_after = "oracle"`.

The default validation mode runs Base, Oracle, and the declared controls.
Approved unsolved tasks set `"validation_mode": "verifier_only"` in
`ci-cases.json`; they run Base and controls without claiming an Oracle pass.
Record the missing full-solution validation explicitly in review/run results.

Keep results, review reports, and raw logs with CI or Harbor run records outside
the task. Do not recreate an evidence summary, `history/`, or Markdown reports
inside `validation/`. Use Git history to retrieve earlier records. Reusable
tools must write outputs to an explicit directory outside the task; some probes
require a disposable task container or GPU and must not run directly on the host.

### Continuous float-reward contract (#142)

By default, tasks use strict binary rewards: omitting `reward_type` (or setting
`"reward_type": "binary"`) in `validation/ci-cases.json` requires integer `0` or
`1`, rejects booleans/floats/strings, and forbids `reward_tolerance`.

Performance, kernel, and multi-module systems benchmarks (see
[`docs/TASK_QUALITY_RUBRIC.md`](../../docs/TASK_QUALITY_RUBRIC.md#part-2-per-task-deterministic-continuous-rubric-0-1))
may explicitly opt into deterministic continuous `[0, 1]` rewards by setting
`"reward_type": "float"` in `validation/ci-cases.json`:

- **Value constraints:** rewards, `expected_reward` values, and rubric leaf
  sub-scores must be finite, non-boolean numbers in `[0.0, 1.0]` (`int` or
  `float`). `NaN`, `+Inf`, `-Inf`, booleans, negative numbers, values `> 1.0`,
  and overflowing integers fail closed in manifest validation, Harbor
  `result.json` parsing (`task_ci.py result_reward` / `check-result`), and
  reward publishing.
- **Built-in expectations & tolerance:** `base` defaults to `0.0` and `oracle`
  defaults to `1.0`. Mode A Roofline float tasks whose reference Oracle targets
  a mid-band score (for example, `0.50`–`0.70`) may declare top-level
  `"oracle_expected_reward"` (finite float `> 0.0` and `<= 1.0`) and optional
  `"oracle_reward_tolerance"` (finite float with
  `0.0 <= oracle_reward_tolerance < oracle_expected_reward` so `base = 0.0` can
  never pass `oracle`) in `validation/ci-cases.json`; both are propagated into
  `task_ci.py cases` for the built-in `oracle` case and are forbidden in binary
  or `verifier_only` mode. Individual float control cases may specify an
  optional finite, non-negative `reward_tolerance`; matching checks
  `abs(actual - expected) <= reward_tolerance` (`rel_tol=0.0`, exact equality
  when omitted or `0.0`).
- **Atomic `0644` dual reward & rubric publishing:** sanitize `/logs/verifier`
  at startup with `sanitize_verifier_log_dir`, then publish `reward.txt`
  (`repr(float(score)) + "\n"`), optional structured `rubric.json`
  (`{"reward": float(score), "rubric": {...}}\n`), and `reward.json` atomically
  via temp files created with mode `0644` and `fsync`, replacing `reward.json`
  last so Harbor never observes a new JSON reward alongside a stale text or
  rubric file. Use `templates/harbor-task/float_reward.py`
  (`write_float_reward_atomic(..., rubric=...)`) for float-reward tasks; when
  `rubric` is omitted, `reward.json` is `{"reward": float(score)}\n` and any
  pre-existing `rubric.json` is removed before replacing `reward.json`; when
  `rubric` is provided, rubric key segments cannot contain `.` (keeping nested
  paths bijective), `reward.json` carries flat Harbor 0.22/0.28-compatible
  numeric keys (`{"reward": score, "rubric.<milestone>": sub_score, ...}\n`)
  because Harbor's `VerifierResult` enforces `dict[str, float | int]` in
  `reward.json`, and `rubric.json` preserves the structured nested tree.
  `templates/python-harbor-nonroot/verifier_lib.py`'s `write_reward_atomic`
  remains strictly binary `0`/`1` for existing vendored tasks.
- **Trusted out-of-process timing and collection boundaries:** request
  generation, reference answers, authoritative wall-clock timing, deadline
  enforcement, and reward writing must execute outside the candidate serving
  container / untrusted agent process. Stop timers immediately after
  synchronized execution and bounded sample transfer—do not include disk
  serialization, verification, or grading inside the timed window (see #131).
  Never trust candidate or remote timestamps for deadlines or compilation
  claims, and bind every graded result to immutable source, image, and
  baseline hashes captured before grading.

## Image manifest

`environment/image-manifest.json` contains the retained `image_id` and a `files`
mapping from paths relative to `environment/` to SHA-256 values. Always record
`Dockerfile`, the dependency lock (`lock/requirements.txt` for Python targets, `lock/package-lock.json` for Node targets), and `lock/manifest.json`; additional input
files use the same mapping. The source revision and cutoff remain in `task.toml`
and the hashed lock manifest.

Only special builds need a `build` object, with the actual `dockerfile`,
`parent_image_id`, or non-default `args`. An incremental recipe must also have
its hash in `files`. Keep tags, registry references, timestamps, package
inventories, and validation conclusions with external build/run records.

```bash
python3 tools/normalize_image_manifests.py
python3 tools/normalize_image_manifests.py --check
```

Both commands verify recorded hashes against current files. They do not refresh
stale hashes or change image IDs. Resolve mismatches against the actual build;
matching file hashes alone do not establish a successful build or verification.

## Verifier Threat Model (`TM-1`..`TM-9`)

Harbor's default shared verifier runs inside the agent's container after the agent finishes. Every non-trivial task verifier and its negative cheat controls in `validation/ci-cases.json` should account for the following formal threat model (implemented as reusable primitives in `templates/python-harbor-nonroot/verifier_lib.py`):

| ID | Threat | Attack Mechanism | Required Mitigation |
|---|---|---|---|
| **TM-1** | Unauthenticated verdict channel | Candidate code can still monkeypatch how the unprivileged worker serializes raw observations for individual checks when both run in the same process. | Keep expected values and pass/fail decisions exclusively in the trusted root parent. Include end-to-end checks with numeric outputs such as loss and gradients that require solving the underlying problem to produce. |
| **TM-2** | Persistent agent process / spoofed keepalive | Agent leaves a daemon running or double-forks a process with `ppid=1` and `argv=["sleep", "infinity"]` to survive cleanup and interfere during verification. | Run convergent cleanup (`terminate_agent_processes`) until two consecutive `/proc` scans find zero non-exempt `agent` processes; exempt only PID 1 and a keepalive whose `starttime` matches container startup. |
| **TM-3** | Symlink / FIFO / TOCTOU against root | Agent plants a symlink or FIFO in `/workspace` so a root-side `chmod` or file read modifies or hangs on host/system files. | Never call path-based `chmod`/`chown` on agent-owned trees; snapshot candidate source via `O_RDONLY \| O_NOFOLLOW \| O_NONBLOCK` + `fstat` (`copy_tree_nofollow`) into a root-owned read-only copy (`0555`/`0444`). |
| **TM-4** | Forced early exit | Candidate calls `os._exit(0)`, `sys.exit(0)`, `raise SystemExit(0)`, or `process.exit(0)` to short-circuit a test runner with exit code 0. | Parent verifies non-empty observation outputs for every required test case and nonce; missing or partial observations fail closed to reward `0`. |
| **TM-5** | Top-level dependency shadowing / import hooks | Agent creates `torch.py`, `numpy.py`, `ray.py`, `sitecustomize.py`, `.pth`, or registers `atexit` hooks to hijack verifier imports. | Run the worker under `setpriv` + `env -i` + `python3 -I`, lock `site-packages` as root-owned `go-w`, and append the read-only candidate snapshot **after** stdlib and `site-packages`. |
| **TM-6** | Input memorization / special-casing | Candidate hardcodes responses for fixed examples shown in `instruction.md` or static verifier constants. | Root parent randomizes test inputs per run (shapes, masks, numeric values) and independently computes reference expectations; verifier never reuses `instruction.md` numeric examples. |
| **TM-7** | Verifier / `/proc` / env snooping | Candidate inspects `/tests`, `/solution`, `/trusted`, `/proc`, `sys.argv`, or test env vars to alter behavior during verification. | Keep verifier scripts/expectations out of unprivileged readable paths, strip environment with `env -i`, and screen real rollouts with `tools/rollout_hack_screen.py`. |
| **TM-8** | Reward / log tampering or fail-open | A verifier crash can leave an invalid or partial reward. | Initialize both rewards to `0` at verifier start, grade in a root-owned directory, and publish the final binary reward atomically. |
| **TM-9** | Harbor verifier log directory and reward precedence | Harbor 0.22.0 gives a pre-existing `reward.json` precedence over `reward.txt` and opens `test-stdout.txt` before the verifier entry point in an agent-writable directory (issue #128). | Run `sanitize_verifier_log_dir` before grading and atomically publish `reward.txt` and `reward.json` with mode `0644`. Upgrade the host Harbor CLI to 0.25.0 or newer (0.28.0 for current local validation) to address log redirection that occurs before the verifier starts. |

### Stopping leftover and timed-out agent processes (#134)

Under Harbor's Docker environment (0.22.0–0.28.0), timing out the agent only
terminates the host-side `docker compose exec` client
(`DockerEnvironment._terminate_process`); processes already running inside the
container can continue editing the workspace and competing for CPU/GPU during
artifact collection and verification (issue #134).

For tasks with a non-root `[agent].user`, stop remaining agent processes at the
very start of `tests/test.sh`, before protecting `/tests`, sanitizing
`/logs/verifier`, or inspecting the workspace:

```bash
pkill -KILL -u <agent_user> || true
sleep 1
pkill -KILL -u <agent_user> || true
```

The second pass catches children spawned between the first signal and process
exit. (Existing Node tasks such as `pi-agent-trace`, `pi-background-fork`, and
`pi-background-processes` poll with `pgrep -u node` after `pkill -9 -u node`,
while `nemo-gym-anthropic-responses-bridge` currently uses a single pass.)

**Keepalive caveat (`TM-2`):** If the container's startup keepalive
(`sleep infinity`, or a Rosetta binfmt wrapper on emulated hosts) is a child
process running as `<agent_user>`, an unconditional
`pkill -KILL -u <agent_user>` can kill the keepalive and terminate the
container. In that setup—and to defeat double-forked keepalive spoofing—use the
convergent `/proc` reaper `terminate_agent_processes` from
`templates/python-harbor-nonroot/verifier_lib.py` (or the inline equivalent used
by migrated vLLM tasks such as `tasks/vllm-mooncake-eagle-load-mask/tests/test.sh`),
which exempts only PID 1 and its verified startup keepalive.

Tasks still running `[agent].user = "root"` (legacy allowlist in
`.github/scripts/task_ci.py`, tracked in #144) cannot use per-user `pkill` and
depend on the upstream Harbor timeout fix tracked in #134.
