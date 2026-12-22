# Maintain resident route metadata on the write path

In `mooncake-store-rs` (`/workspace/mooncake/mooncake-store-rs`), `LocalRouteTable` currently retains a full owned `ObjectRoute` per key and rebuilds reverse indexes and `ClientRuntimeId` values from owned fields on writes, deletes, and readability checks. In a release build for common hot routes (`<tenant>::<logical_key>`, default compatibility descriptor, no cold/NoF backing, no storage policy, and no explicit identity overrides), the table consumes roughly 2.26 KiB RSS/key with 1 DRAM replica and 3.41 KiB RSS/key with 3 DRAM replicas.

Optimize resident storage, reverse indexes, gauge maintenance, and readable-owner lookups offline across `mooncake-store-authority` and `mooncake-store-route` using the installed crates.

## Public API contract

1. Export `mooncake_store_authority::ReadableOwners` deriving `Clone, Debug, Default`, with:
   - `pub fn from_runtimes(runtimes: BTreeSet<ClientRuntimeId>) -> Self`
   - `pub fn contains(&self, name: &str, epoch: u64) -> bool` (exact owner name and epoch match)
   - `pub fn contains_at_or_after(&self, name: &str, epoch: u64) -> bool` (owner name matches with any readable epoch `>= epoch`)
2. Update `mooncake_store_authority::route_has_readable_replicas` and `LocalRouteTable::contains_and_evict_unreadable` to accept `&ReadableOwners` instead of `&BTreeSet<ClientRuntimeId>`:
   - `pub fn route_has_readable_replicas(route: &ObjectRoute, readable: &ReadableOwners) -> bool`
   - `pub fn contains_and_evict_unreadable(&mut self, keys: &[ObjectKey], readable: &ReadableOwners) -> Vec<bool>`
3. Update `mooncake-store-route` (`src/mesh/registry.rs`) so `update_readable_filter` stores a `ReadableOwners` index, while keeping `mooncake_store_route::route_has_readable_replicas(namespace: &str, route: &ObjectRoute) -> bool` unchanged.
4. Update `mooncake-store-authority` unit tests so `cargo test --locked --offline -p mooncake-store-authority -p mooncake-store-route --lib` continues to pass with zero warnings (`warnings = "deny"`).

## Required behavior

- **Owned value semantics:** Keep `mooncake-store-core`, the wire format, and public `ObjectRoute` types unchanged. Returned `ObjectRoute` values from `get`, `get_many`, `get_record`, `get_records`, `list_routes`, `list_in_scope`, `list_reuse_candidates`, and owner pages must be independent owned values (mutating a returned value must not alter table state) and preserve every field accurately—including keys differing from the map key, explicit vs derived identity fields (`namespace`, `logical_key`, `canonical_key`, `sharing_scope`, `qos_tier`), non-default `CompatibilityDescriptor`, `storage_policy`, `cold_backing` (with optional checksum and cold replicas), `nof_backing`, empty/single/multiple replicas, all `ReplicaTier` variants, and optional `allocation_id`/`offset`/`checksum`.
- **Readability semantics:** A route is readable iff it has a hot replica matching an exact readable `(stable_id, epoch)` via `contains`, OR a `ColdBackingState::Materialized` cold backing whose primary or any cold replica owner matches via `contains_at_or_after` (same or newer epoch of the same `stable_id`). Non-materialized cold states (`PendingOffload`, `PendingDelete`) do not make a route readable without a readable hot replica.
- **Write-path gauges:** Maintain `RouteGaugeSnapshot` directly on the write/replace/CAS/delete/eviction path with exact counts by tenant and `(ClientRuntimeId, tier)`, including duplicate replica entries within a single route. Version-, offset-, and checksum-only updates must not drift gauges, and decrementing a tier/runtime/tenant count to zero must remove its empty entry so draining all routes returns `RouteGaugeSnapshot::default()`.
- **Reverse indexes & conflicts:**
  - Allocation-start lookups (`allocation_route_references`, `allocation_route_reference_keys`) must still track every route sharing `(owner, segment_name, epoch, segment_offset)` regardless of length or generation, report `Conflict` for `allocation_id == 0` or mismatched fields (and in `allocation_route_reference_keys` when multiple `Active` routes share one exact start), ignore non-`Active` routes in `allocation_route_reference_keys`, and shrink cleanly back to `Exact` when a conflicting sibling route is removed.
  - Reuse lookups (`list_reuse_candidates`) must match exact `(tenant, domain, sharing_scope, canonical_key)` identity with no false positives from hash collisions or missing field delimiters, handle multiple routes sharing one reuse identity, and update cleanly on replace/delete.
  - Namespace scope lookups (`list_in_scope`) and owner-page pagination (`list_by_replica_owner_page`, `list_by_replica_owner_page_at_epoch`) must preserve key order and continuation cursors, including for routes with identity overrides.
  - Reclaim per-owner index/epoch entries when an owner no longer holds any live route, while keeping snapshot epochs strictly monotonic across owner drain and reuse so resuming an old cursor with the prior epoch returns `Err(StoreError::StaleEpoch(_))`.
- **Suspect FIFO & tombstones:** Retain existing bounded suspect FIFO behavior (non-renewing on repeated failed probes and identical mirrors, eviction rechecking version and current sampled membership, delete markers recorded on eviction, Tombstones not retaining live records, and NoF/hard-pin protection with explicit delete still working).
- **Scale & memory efficiency:** Significantly reduce release-build process RSS per key for common routes (`<tenant>::<logical_key>`, default compatibility descriptor, no cold/NoF/policy/identity overrides) with both 1 and 3 DRAM replicas per key over 50,000 live entries (target well below half of baseline RSS, e.g., ≤ 1,250 B/key for 1 replica and ≤ 1,800 B/key for 3 replicas), while keeping 50,000-key readability scans fast.
- Do not modify `mooncake-store-core`, `Cargo.toml`, or `Cargo.lock`, and do not add external dependencies, background threads, disk-backed storage, or RPCs.
