# Unified KV Cache Exhaustion Preemption and Transparent Recompute

## Symptom

In `llama-server` with a unified KV cache (`--kv-unified`), when concurrent requests collectively exhaust the shared KV cell pool, a single-token decode allocation failure aborts every active request in the pool even though each request fits on its own.

## Requirements

### 1. CLI and Metrics Contract

- Add `--kv-unified-preempt` / `--no-kv-unified-preempt` (environment variable `LLAMA_ARG_KV_UNIFIED_PREEMPT`, default enabled) as a server option. It applies only when `--kv-unified` is active; when disabled, preserve the existing pool-failure behavior and keep preemption metrics at `0`.
- Expose two Prometheus counters on `/metrics`:
  - `llamacpp:kv_preemptions_total`: number of times a request was paused because the unified KV cache was full.
  - `llamacpp:kv_preempted_tokens_total`: number of tokens whose KV cells were freed by preemption and must be recomputed.
- Recomputed tokens must **not** be counted again as prompt tokens in completion `timings.prompt_n` or `llamacpp:prompt_tokens_total`.

### 2. Preemption, Recompute, and Scheduling Invariants

1. **Idle slot reclamation first**: Before pausing an active request on KV exhaustion, release KV cells held by idle slots.
2. **Preemption eligibility and victim selection**:
   - Only eligible requests may be paused: active processing slots (or paused slots that are actively recomputing and currently hold cells) running `SERVER_TASK_TYPE_COMPLETION`, non-parent, non-child, `n_tokens_shared == 0`, non-aLoRA, text-only (`n_media() == 0`), and holding at least one decoded KV cell (`prompt->n_tokens() - n_undecoded > 0`).
   - Select the newest eligible request (largest `task->id`).
   - **Solo-livelock guard**: If the failing slot is the only eligible candidate, pause it only when at least one other slot can still release cells when it finishes (processing, `!audio_wait`, not `SERVER_TASK_TYPE_TTS` or `SERVER_TASK_TYPE_REALTIME`, and not a paused slot that has not started recomputing). Otherwise return `-1` so the request fails instead of livelocking.
3. **Transparent pause and recompute**:
   - On decode failure caused by full unified KV (`ret == 1`, at `n_batch == 1` or immediately on first failure when speculative decoding is active so draft entries are not split across sub-batches), drop the victim's undecoded batch entries, shift remaining batch and draft batch indices for other slots accordingly, preserve checkpoints and sampler/stream state, discard in-flight draft state, and free only the victim's own KV cells (leaving any cells shared with another slot intact).
   - Replay the victim's exact token history once room is available and resume seamlessly without dropping, duplicating, or erroring tokens. Under greedy decoding (`temperature = 0.0`), both non-streaming and streaming completions must match unpreempted single-request output.
4. **Resume headroom accounting**:
   - A paused slot that has already started recomputing (`prompt->n_tokens() > 0`) must be allowed to continue.
   - If no other slot can release cells, a paused slot resumes immediately.
   - Otherwise, resume only after at least one slot release since it was paused (`preempt_epoch != n_release`) **and** `n_others + n_preempt_tokens + 1 <= n_ctx` (using overflow-safe integer arithmetic), where each other cell-releasing slot contributes `(other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1`.
5. **Pause-aware slot admission gating**:
   - While any slot is paused (`is_paused == true`), `server_slot_sched::select` must return no slot (`id_slot == -1`), including requests pinned to a specific `id_slot`.
6. **Order-preserving deferred queue drain**:
   - When waking deferred tasks for a released slot (or when a paused request finishes recomputing and resumes), move all deferred tasks to the front of the main queue in arrival order, placing only the first task requesting `id_slot` ahead of the remaining deferred tasks so extra tasks are not repeatedly re-deferred out of order.

### 3. Component Interface Contract

The component test suite exercises these declarations directly in `tools/server/server-slot-sched.h` and `tools/server/server-queue.h`:

- `server_slot_info` fields (with defaults):
  - `bool is_running = false;`
  - `bool is_paused = false;`
  - `bool is_alora = false;`
  - `bool is_text_only = true;`
  - `bool audio_wait = false;`
  - `uint64_t preempt_epoch = 0;`
  - `int32_t n_preempt_tokens = 0;`
- `server_slot_sched`:
  - `int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;`
  - `bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;`
- `server_queue`:
  - `void pop_deferred_tasks(int id_slot);`
