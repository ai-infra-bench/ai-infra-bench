# Cross-Rank Global Microbatch Balancing

When training with document-masked attention, equal-length packed microbatches can vary widely in compute cost. Because data-parallel ranks synchronize on every microbatch, each step runs at the speed of its slowest rank. Reordering only a rank's own window leaves windows unbalanced whenever one rank holds several heavy microbatches.

Implement and export `GlobalBalancer` (subclassing `MicrobatchBalancer` with a matching `Config`) and wire `dp_ranks` from `Trainer` through `GrainDataLoader` so data-parallel groups coordinate microbatch balancing across ranks:

- **Global optimality and conservation**: Over each window, train every microbatch across the data-parallel group once—preserving exact values for arbitrary picklable microbatches including nested structures and heterogeneous tensors—while assigning microbatches to steps to minimize the sum of per-step maximum costs.
- **Locality and determinism**: Within each step, keep microbatches on their owning rank whenever possible to minimize transfers, with deterministic cross-rank tie-breaking so peers sharing a data-parallel coordinate (such as context-parallel peers under any mesh rank ordering) yield identical sequences.
- **Mesh scoping and edge cases**: Scope communication to the caller's `dp_ranks` group; handle `dp_world_size == 1` without collectives; raise `ValueError` when `dp_world_size > 1` and `dp_ranks` is `None`.
- **Resumability, deadlock freedom, and shutdown**: Preserve mid-window Grain `get_state`/`set_state` resume determinism, handle mutual swaps across differing payload sizes without deadlock, and provide `MicrobatchBalancer.close()` (called by `GrainDataLoader` before closing its iterator) so a waiting rank unblocks promptly with `RuntimeError` instead of hanging or falling back to local data if a peer stalls.
