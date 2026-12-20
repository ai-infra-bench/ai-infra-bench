## Summary

<!-- Describe the problem or change concisely in English. Link the Task Claim or related issue (e.g., Fixes #..., Closes #...). -->

## Pre-Submit Checklist

### Scope & Repository Hygiene (All PRs)
- [ ] **Scoped & English-only:** Single focused task or infrastructure change; PR description, code, comments, and task instructions are in English.
- [ ] **No committed run artifacts:** No `runs/`, `trajectories/`, or `*.zip` archives in the diff (host run logs, trajectories, and trial bundles externally, e.g., via a fork Release).
- [ ] **Static checks pass:** `python3 .github/scripts/task_ci.py validate` and `python3 tools/benchctl.py validate` succeed on the final commit.

### Task PRs (check all that apply, or mark N/A for non-task PRs)
- [ ] **Project registration:** Any new upstream project is registered in `.github/projects.json` (#137) and attributed in `NOTICE`.
- [ ] **Non-root agent & isolated verifier:** `[agent].user` is non-root and the verifier runs isolated against a read-only candidate snapshot without trusting agent-writable paths (#140, #141).
- [ ] **Verifier startup cleanup & atomic rewards (#128):** Verifier sanitizes `/logs/verifier` at startup and atomically writes `0644` `reward.txt` and `reward.json`.
- [ ] **Final-snapshot §4 model trials & hack screen:** Completed all required [`CONTRIBUTING.md` §4](CONTRIBUTING.md#4-run-model-trials) model trials on the final task snapshot and screened every reward-1 rollout with `tools/rollout_hack_screen.py` plus manual review.

## Evidence & Validation

<!--
For Task PRs, include the sections from CONTRIBUTING.md §5:
- Problem, Task (pinned base commit & end-to-end boundary), Environment (hardware & retained image ID)
- Validation summary (self-review findings, Base / Oracle / control matrix results, links to external run records)
- Model trials table (model, harness, reasoning effort, task commit, reward, passed/total, hack-screen result or failure attribution, link to run record)
- Limitations

For non-task PRs, summarize the tests and verification commands run.
-->
