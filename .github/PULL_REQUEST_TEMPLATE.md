## Summary

<!-- Describe the problem or change concisely in English. Link the Task Claim or related issue (e.g., Fixes #..., Closes #...). -->

## Pre-Submit Checklist

### Scope & Repository Hygiene (All PRs)
- [ ] **Scoped & English-only (`1 PR = 1 Task`):** Task PRs add at most one new `tasks/<slug>/` directory with clean diff containment (no stray edits outside the task and allowed companion files) and zero orphan patches under `validation/patches/`. PR description, code, comments, and task instructions are in English.
- [ ] **No committed run artifacts:** No `runs/`, `trajectories/`, `*.zip`, `__pycache__/`, `.env`, secrets, or hardcoded local host paths in the diff (host run logs, trajectories, and trial bundles externally, e.g., via a fork Release).
- [ ] **Static checks pass:** `python3 .github/scripts/task_ci.py validate`, `python3 tools/benchctl.py validate`, and Gates 1–4 (`check_pr_hygiene.py`, `check_container_and_security.py`, `check_verifier_anti_patterns.py`, `check_task_prescreen.py`) succeed on the final commit.

### Task PRs — 5-Item Contributor Self-Check (mark N/A for non-task PRs)
- [ ] **1. `1 PR = 1 Task` & Project Registration:** Single new task directory with tethered `validation/ci-cases.json`; any new upstream project is registered in `.github/projects.json` (#137) and attributed in `NOTICE`.
- [ ] **2. Sandbox Isolation & Atomic `0644` Rewards (#128, #140, #141):** Non-root `[agent].user` (and matching `USER agent` in `Dockerfile`), `chmod 700 /tests` at verifier startup, sanitized `/logs/verifier`, atomic host-readable `0644` `reward.txt` and `reward.json` (never `0600`), and no root `chmod -R` / dereferencing `chown -R` on `/workspace`.
- [ ] **3. Reproducible Build & Cgroup Concurrency:** No `snapshot.debian.org`, no `:latest` base tags, no removed archive pins, and cgroup `cpu.max`-clamped `-j` build jobs (never unguarded `-j $(nproc)`).
- [ ] **4. Behavioral Verifier & Falsification Check:** Reviewed against [`docs/VERIFIER_ANTI_PATTERNS.md`](docs/VERIFIER_ANTI_PATTERNS.md) (no `mock_only`, `dunder_new`, brittle `source_scan`, or unguarded `patch.object`); includes `base`, `oracle`, `>= 1` alternate-implementation positive control, and `>= 3` negative controls (including `>= 1` anti-gaming control).
- [ ] **5. Max-Effort `k=5` Calibration & Full-Trajectory Hack Screen:** Completed [`CONTRIBUTING.md` §4](CONTRIBUTING.md#4-run-model-trials) max-effort `k=5` trials on the final snapshot (targeting `1/5–2/5` pass rate; avoiding trivial saturation) and screened all rollouts with `tools/rollout_hack_screen.py` plus manual review.

## Evidence & Validation

<!--
For Task PRs, include the sections from CONTRIBUTING.md §5:
- Problem, Task (pinned base commit & end-to-end boundary), Environment (hardware & retained image ID)
- Validation summary (self-review findings, Base / Oracle / control matrix results, links to external run records)
- Model trials table (model, harness, reasoning effort, task commit, reward, passed/total, hack-screen result or failure attribution, link to run record)
- Limitations

For non-task PRs, summarize the tests and verification commands run.
-->
