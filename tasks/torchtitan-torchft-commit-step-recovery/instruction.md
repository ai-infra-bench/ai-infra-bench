In TorchTitan's TorchFT integration under per-step quorum mode (`fault_tolerance.enable=True`, `fault_tolerance.semi_sync_method=None`), replica groups currently drift out of sync whenever a commit vote fails or a replica heals from another group.

Observed failure modes:

- **Uncommitted attempts still advance training state and side effects.** When TorchFT votes a step out (`should_commit()` returns `False`), `FaultTolerantTrainer` and `FaultTolerantTrainingEngine` still increment the completed step, step the LR schedule and EMA, emit logs and cross-replica reductions, save checkpoints, trigger validation, and step the profiler. A failing replica then retries on the next step number and learning rate instead of replaying the uncommitted step, and saved checkpoints can carry step numbers containing fewer committed updates than recorded.
- **Recovery state is overwritten.** When a replica heals from a healthy peer (moving forward or backward, whether recovery runs during `should_commit()` under an async quorum or during `start_quorum()` under a synchronous quorum), `optim_step()` overwrites the recovered step with the step computed before recovery. Healing replicas diverge in step number, learning rate schedule, checkpointing, and validation cadence.
- **Cross-replica logging hangs and stale LR/window metrics.** Deciding whether to log before the commit vote causes replica groups that commit the same step (after different retry or recovery histories) to disagree on entering the `loss_sync_pg` collective reductions, deadlocking until process-group timeout. Logging also reports the pre-step scheduler LR instead of the actual LR the optimizer stepped with (which differs after recovery or when resuming with `lr_scheduler` excluded while optimizer param-group LRs are loaded from checkpoint). In addition, retrying a voted-out step resets the metrics window prematurely, and forward or backward recovery jumps corrupt the window's committed-step divisor (potentially dividing by zero or a negative count on backward recovery onto a log step).
- **Training timeout reduction is skipped after resume or recovery.** Process-group timeouts only switch to `comm.train_timeout_seconds` when the completed step equals `1`, so a process that resumes or recovers past step `1` never lowers its timeouts.
- **Checkpoints omit TorchFT manager state on resume.** Persistent checkpoints do not record TorchFT's manager state under per-step quorum, causing resumed replica groups to lose their committed step when reporting to the lighthouse. Conversely, semi-sync mode (`semi_sync_method` set) must not persist manager state into checkpoints because its step advances only on syncs, and the in-memory recovery `state_dict()` callback must never include manager state because TorchFT transfers its own.
- **Unbounded commit retries and incompatible optimizer configs.** Per-step quorum lacks a bounded retry setting on `TorchFTManager.Config` / `FaultTolerance`, and trainer config construction does not reject non-TorchFT optimizer configs when per-step quorum is active.

Required behavior:

1. **Commit-gated step, optimizer state, and loop side effects (per-step quorum only):**
   - Call `should_commit()` at most once per step.
   - When a step is not committed, do not update parameters, do not advance the completed step, LR schedule epoch, param-group LRs, or EMA, and do not log, run cross-replica log reductions (`loss_sync_pg`), save checkpoints, validate, or step the profiler. The next attempt retries the same step with the same LR epoch and param-group LRs—even when the scheduler epoch diverges from the completed step (such as resuming with `lr_scheduler` excluded while optimizer state supplies a checkpoint LR).
   - When a step commits, advance the completed step by one, step the LR schedule and EMA (if configured), and proceed with logging, checkpointing, validation, and profiler stepping.
   - Per-step quorum fault tolerance requires `optim` to be a `TorchFTOptim.Config` and `optim.optimizer` to be a `TorchFTOptimizersContainer.Config`; constructing `FaultTolerantTrainer.Config` with incompatible optimizer configs when `fault_tolerance.enable=True` and `fault_tolerance.semi_sync_method=None` must raise `ValueError`.
   - Semi-sync and disabled modes continue to behave without per-step commit gating.

2. **Recovery preservation (forward and backward jumps):**
   - Preserve the train state step and LR schedule loaded by recovery during either `should_commit()` (async quorum) or `start_quorum()` (synchronous quorum), whether the subsequent commit vote passes or fails.
   - If the vote fails after recovery, keep the recovered step and LR state unchanged; the next committed step advances from that recovered state. If the vote passes, advance by one from the recovered state.

3. **Logging agreement, actual stepped LR, and metrics window accounting:**
   - Log the learning rate of the first optimizer's first param group from right before the optimizer actually stepped (after any recovery during `optim_step()`). Without `TorchFTOptimizersContainer`, fall back to the param-group LR read before `optim_step()`.
   - After a commit where recovery changed the step, recompute `should_log` on the post-recovery committed step so all replica groups committing that step agree on running the `loss_sync_pg` reductions.
   - Shift the metrics window baseline across recovery jumps (forward or backward, whether the vote passed or failed) so the logged step divisor equals the number of committed steps this replica group actually ran since the previous log (never zero or negative).
   - Retrying a voted-out step must continue the existing metrics window rather than resetting it; FLOPs, tokens, and elapsed time from voted-out attempts remain in the window.

4. **One-time training timeout reduction:**
   - Lower process-group timeouts via `set_pg_timeouts(timeout=timedelta(seconds=config.comm.train_timeout_seconds), parallelism_context=...)` exactly once, after the first committed step of the process—not on uncommitted attempts (even if recovery moved the step) and even when resume or recovery skips past step `1`.

5. **Persistent checkpoint vs. recovery manager state:**
   - Under per-step quorum (`use_async_quorum=True`), persistent checkpoints save and restore TorchFT's manager state alongside train state.
   - Under semi-sync mode (`use_async_quorum=False`), persistent checkpoints do not include manager state and loading leaves the manager's step unchanged.
   - The in-memory recovery `state_dict()` callback registered via `set_state_dict_fns` must never include TorchFT manager state in either mode.

6. **Public `max_retries` configuration contract:**
   - Add `max_retries: int | None = 10` to `TorchFTManager.Config` (inherited by `FaultTolerance`).
   - Raise `ValueError` in config validation if `max_retries` is not `None` and `< 0` (`0` and `None` are valid).
   - Forward `config.max_retries` to `torchft.Manager(..., max_retries=...)` under per-step quorum (`use_async_quorum=True`); pass `max_retries=None` in semi-sync mode regardless of the configured value.
