# Retain unreadable routes in a bounded suspect FIFO on existence checks

In `mooncake-store-rs` (`/workspace/mooncake/mooncake-store-rs`), existence probes (`is_exist`, `batch_is_exist`, and authority containment checks) consult a cached readable-membership snapshot. When a stale snapshot temporarily omits a live replica owner after a successful write, an existence probe permanently deletes the object's route, breaking subsequent existence checks and reads even after membership recovers or the readable filter is disabled.

Fix this offline across `mooncake-store-authority`, `mooncake-store-route`, and `mooncake-store-client` using the installed crates.

## Required behavior

- When an existence probe finds no readable hot replica or readable materialized cold copy, return `false` and retain the route as suspect in a bounded per-authority FIFO (default 128 MiB estimated retained-route budget, accounting for dynamic route fields and derived index overhead) rather than deleting it immediately.
- Keep retained suspect routes visible to reads, create-conflict CAS, and recovery paths. When membership recovers or the filter is disabled, probes must immediately report present and clear the suspect mark without TOCTOU races against concurrent filter updates, while keeping shared-read concurrency when the filter is disabled and no queried keys are suspect.
- Treat a route as readable if it has a readable hot replica (exact owner epoch) or a materialized cold-backing copy whose primary or replica owner is readable at the same or a newer epoch of the same `stable_id`. Protect NoF-backed and hard-pinned routes from suspect eviction while preserving explicit deletion.
- Repeated failed probes and identical mirrored updates must not renew FIFO age; live mutations or explicit removals clear suspect status.
- On budget overflow (including oversized single routes), evict oldest entries only after rechecking that both route version and current sampled membership still match an unreadable, unprotected route, using the existing delete-marker path.
- Do not add external dependencies, RPCs, background threads, or public configuration knobs.
