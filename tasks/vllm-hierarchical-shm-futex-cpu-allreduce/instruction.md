# Problem Statement

Data-parallel serving runs a small CPU tensor all-reduce on every decode step (`vllm.distributed.utils.cpu_all_reduce_`, `GroupCoordinator.cpu_all_reduce_`, and `ParallelConfig.sync_dp_state`) to synchronize unfinished-work flags, pause consensus, and scheduler state across ranks.

Currently, `cpu_all_reduce_` always executes point-to-point recursive doubling over Gloo sockets. Even for small contiguous tensors (such as `[6, world_size]` `int32` or `float32` metadata), Gloo socket I/O threads and condition-variable wakeups add roughly 80 us of latency per step on 3 ranks (and more at larger world sizes).

## Requirements

Optimize `vllm.distributed.utils.cpu_all_reduce_(tensor, group, timeout=None)` for small contiguous CPU tensors while preserving exact existing semantics and public signatures:

- **Hierarchical shared-memory + inter-node reduction**: Ranks sharing `/dev/shm` on the same node should reduce locally through POSIX shared memory. For multi-node groups where at least two ranks share a node, reduce within each node, run the inter-node reduction across node leaders over Gloo, and broadcast the result back to local peers. Groups with no co-located ranks, or where shared memory is unavailable, must fall back cleanly to Gloo.
- **Low-overhead waiting under rank skew**: Cut steady-state latency well below stock Gloo P2P without burning CPU when ranks arrive skewed (for example, a peer delayed by 10 ms). Keep any spin phase very brief (well under 1 ms) before blocking in the kernel (such as Linux futex or an equivalent kernel wait) rather than spinning with `sched_yield`, so aggregate waiting-rank CPU time stays below 15% of injected skew wait time.
- **Peer-failure and timeout handling**: If a peer exits or is killed (`SIGKILL`) mid-collective, surviving ranks must detect the dead peer and raise `RuntimeError` within 3 s even when `timeout=None`. When a live peer hangs and `timeout` is provided, waiting ranks must raise `RuntimeError` once `timeout` elapses.
- **Exactness, fallback, and cleanup**:
  - Mutate `tensor` in place, return `tensor`, and produce bitwise-identical SUM results across all ranks for `int8`, `uint8`, `int16`, `int32`, `int64`, `float16`, `float32`, and `float64` across both power-of-two and non-power-of-two world sizes.
  - Support both registered and stateless Gloo process groups, fall back cleanly to Gloo for oversized, non-contiguous, or unsupported-dtype tensors, and leave zero leaked files in `/dev/shm`.

## Evaluation

Submissions are graded across multi-process Gloo ranks on functional correctness (single-node, multi-node, stateless groups, DP state sync, dtypes, fallbacks), kernel CPU usage under skewed rank arrival, bounded `RuntimeError` on `SIGKILL`ed and timed-out peers, `/dev/shm` hygiene, and parent-timed latency speedup (p25/p50/p90) over stock Gloo P2P.
