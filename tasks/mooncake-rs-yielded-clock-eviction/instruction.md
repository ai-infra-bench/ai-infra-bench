# Reduce Tracker Lock Contention During Store-RS CLOCK Eviction Scans

## Problem

In `mooncake-store-rs/crates/mooncake-store-client`, the hot-replica tracker (`HotReplicaTracker` and `StorageClockState` in `src/client/state_store.rs` and `src/client/cold_tier_state.rs`) holds the tracker mutex continuously across an entire CLOCK victim-selection sweep. On large resident rings (512K–1M+ slots) where replicas are read-hot, a single scan inspects millions of slots while holding the lock, stalling concurrent reader threads calling `report_route_hits` or `mark_hot_keys` for tens of milliseconds at p99.

Redesign CLOCK victim selection and tracker synchronization in `mooncake-store-client` to deliver sub-millisecond p99 hit-report latency under concurrent scanning on large hot rings while preserving all eviction safety invariants and cold-pick performance.

## Requirements

- **Concurrent Hit-Report Responsiveness**: Allow concurrent hit reports (`StorageOwnerState::report_route_hits` and `HotReplicaTracker::mark_hot_keys`) and ordinary tracker updates to proceed with low tail latency during long CLOCK scans across 512K–1M hot slots with multiple concurrent reporters.
- **Selection & Rebuild Serialization**: Serialize competing victim selections and whole-ring rebuilds/replacements so concurrent pickers or rebuilds cannot corrupt scan cursors, access invalid slots, or lose scan progress.
- **Live Ring Mutation Safety**: Handle concurrent appends, removals/slot reuse, and ring shrinkage safely while a scan is active. Concurrent appends must not push existing matching candidates past the scan budget, and ring shrinkage must terminate the scan cleanly without panicking.
- **Bounded Scans & Read-Credit Policy**: Preserve CLOCK ordering (cold entries before fresh writes before read-hot entries with two read credits), segment-affinity filtering, and `ColdestLargestFirst` behavior. Bound scan passes so continuous concurrent reheating cannot livelock selection while keeping outer retry budgets bounded. Routine eviction (`pick_victim` and `evict_one_blocking_with_outcome`) must respect read credits; foreground reservation eviction (`evict_one_for_reservation_blocking`) must prefer cold candidates first, and if bounded passes find only read-protected matches must still make forward eviction progress under continuous background reheating (falling back to at most one non-fresh-write protected candidate that has not been re-hit since its final scan visit, subject to all normal route, allocation-identity, hard-pin, and read-pin checks).
- **Pin Protection & Scope**: Never evict hard-pinned routes or allocations holding active read pins. Keep all changes inside `mooncake-store-rs/crates/mooncake-store-client/src/`, keep existing crate APIs and unit tests intact, and do not modify `Cargo.toml`, `Cargo.lock`, or `build.rs`.

## Verification

Evaluation compiles your workspace snapshot offline (`--release --locked --offline`) and verifies correctness, pin protection, concurrent shrink/append/reheat safety, cold-pick non-regression, and parent-timed contended hit-report p99 latency. Existing crate tests can be run offline via:

```bash
cargo test --manifest-path mooncake-store-rs/Cargo.toml --release --locked --offline -p mooncake-store-client --lib clock -- --test-threads=1
```
