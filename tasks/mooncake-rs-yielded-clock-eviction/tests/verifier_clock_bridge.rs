// Trusted read-only forwarding bridge injected via root-owned `include!()` wrapper.
// Contains ZERO test logic, ZERO assertions, ZERO IPC, and ZERO state.
#[allow(dead_code, unused_imports, clippy::all)]
pub mod __verifier_clock_bridge {
    use std::sync::Arc;

    use mooncake_store_core::{
        ClientRuntimeId, ObjectKey, ObjectRoute, Result as StoreResult, SegmentName,
    };

    use super::{
        ClockEntryId, ColdTierEvictionPriorityPolicy, HotReplicaTracker, StorageOwnerState,
        StoreClient,
    };

    #[derive(Clone, Copy, Debug)]
    pub enum VerifierEvictionPolicy {
        Clock,
        ColdestLargestFirst,
    }

    impl VerifierEvictionPolicy {
        fn into_inner(self) -> ColdTierEvictionPriorityPolicy {
            match self {
                Self::Clock => ColdTierEvictionPriorityPolicy::Clock,
                Self::ColdestLargestFirst => ColdTierEvictionPriorityPolicy::ColdestLargestFirst,
            }
        }
    }

    pub struct VerifierClockEntry(ClockEntryId);

    impl VerifierClockEntry {
        pub fn route_key(&self) -> &str {
            &self.0.route_key.0
        }

        pub fn segment_name(&self) -> &str {
            &self.0.segment_name.0
        }

        pub fn segment_offset(&self) -> u64 {
            self.0.segment_offset
        }

        pub fn allocation_id(&self) -> Option<u64> {
            self.0.allocation_id
        }
    }

    pub struct VerifierTracker(HotReplicaTracker);

    impl VerifierTracker {
        pub fn new_default() -> Self {
            Self(HotReplicaTracker::default())
        }

        pub fn for_runtime(runtime: &ClientRuntimeId) -> Self {
            Self(HotReplicaTracker::for_runtime(runtime))
        }

        pub fn track_route(&self, route: &ObjectRoute, runtime: &ClientRuntimeId) {
            self.0.track_route(route, runtime);
        }

        pub fn untrack_route(&self, route: &ObjectRoute, runtime: &ClientRuntimeId) {
            self.0.untrack_route(route, runtime);
        }

        pub fn mark_hot_keys(&self, keys: &[ObjectKey]) {
            self.0.mark_hot_keys(keys);
        }

        pub fn rebuild(&self, routes: &[ObjectRoute], runtime: &ClientRuntimeId) {
            self.0.rebuild(routes, runtime);
        }

        pub fn remove_id(&self, id: &VerifierClockEntry) {
            self.0.remove_id(&id.0);
        }

        pub fn pick_victim(
            &self,
            preferred_segment: Option<&SegmentName>,
            policy: VerifierEvictionPolicy,
            scan_limit: usize,
        ) -> Option<VerifierClockEntry> {
            self.0
                .pick_victim(preferred_segment, policy.into_inner(), scan_limit)
                .map(VerifierClockEntry)
        }
    }

    #[derive(Clone)]
    pub struct VerifierOwner(Arc<StorageOwnerState>);

    impl VerifierOwner {
        pub fn from_client(client: &StoreClient) -> Self {
            Self(Arc::clone(&client.storage_owner))
        }

        pub fn client_runtime(client: &StoreClient) -> ClientRuntimeId {
            client.lease.runtime.clone()
        }

        pub fn track_route(&self, route: &ObjectRoute) {
            self.0.track_route(route);
        }

        pub fn sync_route(&self, route: &ObjectRoute) {
            self.0.sync_route(route);
        }

        pub fn report_route_hits(&self, keys: &[ObjectKey]) -> u64 {
            self.0.report_route_hits(keys).bytes
        }

        pub fn hot_track_route(&self, route: &ObjectRoute, runtime: &ClientRuntimeId) {
            self.0.hot_replicas.track_route(route, runtime);
        }

        pub fn hot_rebuild(&self, routes: &[ObjectRoute], runtime: &ClientRuntimeId) {
            self.0.hot_replicas.rebuild(routes, runtime);
        }

        pub fn hot_remove_id(&self, id: &VerifierClockEntry) {
            self.0.hot_replicas.remove_id(&id.0);
        }

        pub fn hot_pick_victim(
            &self,
            preferred_segment: Option<&SegmentName>,
            policy: VerifierEvictionPolicy,
            scan_limit: usize,
        ) -> Option<VerifierClockEntry> {
            self.0
                .hot_replicas
                .pick_victim(preferred_segment, policy.into_inner(), scan_limit)
                .map(VerifierClockEntry)
        }

        pub fn pin_read(&self, segment: &SegmentName, offset: u64) {
            self.0.read_pin_registry.pin(segment, offset);
        }

        pub fn unpin_read(&self, segment: &SegmentName, offset: u64) {
            self.0.read_pin_registry.unpin(segment, offset);
        }

        pub fn evict_one_for_reservation_blocking(
            &self,
            preferred_segment: Option<&SegmentName>,
        ) -> StoreResult<bool> {
            self.0.evict_one_for_reservation_blocking(preferred_segment)
        }

        pub fn evict_one_blocking_made_progress(
            &self,
            preferred_segment: Option<&SegmentName>,
        ) -> StoreResult<bool> {
            Ok(self
                .0
                .evict_one_blocking_with_outcome(preferred_segment)?
                .made_progress)
        }
    }
}
