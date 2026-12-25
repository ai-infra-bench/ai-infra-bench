use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use mooncake_store_core::{
    ClientEndpointSet, ClientEpoch, ClientLease, ClientLifecycleState, ClientRuntimeId,
    ClientStableId, ColdBackingReplica, ColdBackingRoute, ColdBackingState,
    CompatibilityDescriptor, MetadataBackend, ObjectKey, ObjectRoute, ReplicaRoute, ReplicaTier,
    RouteControlMode, RouteState, RouteVersion, SegmentName, StoreError,
};
use mooncake_store_route::{
    build_route_directory, route_has_readable_replicas, update_readable_filter,
    RouteControlRequest, RouteControlResponse, RouteControlTransport, RouteMembershipProvider,
    DEFAULT_ROUTE_OWNER_PAGE_SIZE,
};
use mooncake_store_rs_metadata::InMemoryMetadataBackend;

fn emit_pass(case_name: &str) {
    let nonce = std::env::var("VERIFIER_NONCE").expect("VERIFIER_NONCE must be set");
    println!("VERIFIER_PASS:{nonce}:{case_name}");
}

struct NoopControlTransport;

impl RouteControlTransport for NoopControlTransport {
    fn send_route_control(
        &self,
        _target: &ClientLease,
        _request: RouteControlRequest,
    ) -> mooncake_store_core::Result<RouteControlResponse> {
        Err(StoreError::InvalidState(
            "unexpected remote control RPC in local authority test".into(),
        ))
    }
}

struct StaticMembership {
    leases: Vec<ClientLease>,
}

impl RouteMembershipProvider for StaticMembership {
    fn live_clients(
        &self,
        _refresh: bool,
        _reason: &'static str,
    ) -> mooncake_store_core::Result<Vec<ClientLease>> {
        Ok(self.leases.clone())
    }

    fn reconcile_suspects(&self, _leases: &[ClientLease]) {}

    fn is_suspect(&self, _runtime: &ClientRuntimeId) -> bool {
        false
    }

    fn mark_suspect(
        &self,
        _runtime: ClientRuntimeId,
        _now: Instant,
        _lease: Option<&ClientLease>,
    ) {
    }

    fn clear_suspect(&self, _runtime: &ClientRuntimeId) {}
}

fn make_route(key: &ObjectKey, owner: ClientRuntimeId) -> ObjectRoute {
    ObjectRoute {
        storage_policy: None,
        key: key.clone(),
        namespace: None,
        logical_key: None,
        canonical_key: None,
        sharing_scope: None,
        qos_tier: None,
        version: RouteVersion(1),
        state: RouteState::Active,
        compatibility: CompatibilityDescriptor::default(),
        replicas: vec![ReplicaRoute {
            owner,
            segment_name: SegmentName::new("seg-route"),
            allocation_id: Some(1),
            offset: Some(0),
            segment_offset: 0,
            length: 64,
            checksum: None,
            tier: ReplicaTier::Dram,
            priority: 0,
        }],
        cold_backing: None,
        nof_backing: None,
    }
}

#[test]
fn case_route_has_readable_replicas_cold_successor_and_unreadable() {
    let namespace = "verifier-route-readable-replicas";
    let key = ObjectKey::new("cold-route-check");
    let mut route = make_route(&key, ClientRuntimeId::new("hot-a", ClientEpoch(1)));
    route.cold_backing = Some(ColdBackingRoute {
        owner: ClientRuntimeId::new("cold-prim", ClientEpoch(1)),
        cold_tier_id: "ssd-0".into(),
        object_locator: "cold://obj".into(),
        length: 64,
        checksum: None,
        state: ColdBackingState::Materialized,
        replicas: vec![ColdBackingReplica {
            owner: ClientRuntimeId::new("cold-rep", ClientEpoch(1)),
            cold_tier_id: "ssd-1".into(),
            object_locator: "cold://obj-rep".into(),
        }],
    });

    // Filter disabled -> readable.
    update_readable_filter(namespace, None);
    assert!(route_has_readable_replicas(namespace, &route));

    // Empty filter -> NOT readable even though cold backing is Materialized.
    update_readable_filter(namespace, Some(BTreeSet::new()));
    assert!(
        !route_has_readable_replicas(namespace, &route),
        "materialized cold backing without any readable owner must not report readable"
    );

    // Successor epoch of cold primary -> readable.
    update_readable_filter(
        namespace,
        Some(BTreeSet::from([ClientRuntimeId::new(
            "cold-prim",
            ClientEpoch(2),
        )])),
    );
    assert!(route_has_readable_replicas(namespace, &route));

    // Successor epoch of cold replica -> readable.
    update_readable_filter(
        namespace,
        Some(BTreeSet::from([ClientRuntimeId::new(
            "cold-rep",
            ClientEpoch(4),
        )])),
    );
    assert!(route_has_readable_replicas(namespace, &route));

    // Older epoch of cold primary -> NOT readable.
    update_readable_filter(
        namespace,
        Some(BTreeSet::from([ClientRuntimeId::new(
            "cold-prim",
            ClientEpoch(0),
        )])),
    );
    assert!(!route_has_readable_replicas(namespace, &route));

    // Hot-only route with successor epoch -> NOT readable.
    route.cold_backing = None;
    update_readable_filter(
        namespace,
        Some(BTreeSet::from([ClientRuntimeId::new(
            "hot-a",
            ClientEpoch(2),
        )])),
    );
    assert!(!route_has_readable_replicas(namespace, &route));

    update_readable_filter(namespace, None);
    emit_pass("route::case_route_has_readable_replicas_cold_successor_and_unreadable");
}

#[test]
fn case_route_directory_filter_recovery_and_concurrent_flips() {
    let metadata = Arc::new(InMemoryMetadataBackend::new());
    let namespace = metadata.route_namespace();
    let stable = ClientStableId::new("verifier-authority-node");
    let runtime = ClientRuntimeId::new(stable.0.clone(), ClientEpoch(1));
    let mut endpoints = ClientEndpointSet::default();
    endpoints.labels.insert("route".into(), "true".into());
    endpoints
        .labels
        .insert("route_ephemeral".into(), "false".into());
    let lease = ClientLease {
        runtime: runtime.clone(),
        state: ClientLifecycleState::Active,
        compatibility: CompatibilityDescriptor::default(),
        endpoints,
        expires_at_ms: u64::MAX / 2,
    };
    metadata.upsert_client_lease(&lease).unwrap();

    let directory = build_route_directory(
        RouteControlMode::EmbeddedWrh,
        1,
        DEFAULT_ROUTE_OWNER_PAGE_SIZE * 1024,
        metadata.clone(),
        &lease,
        Arc::new(NoopControlTransport),
        Arc::new(StaticMembership {
            leases: vec![lease.clone()],
        }),
    );

    let key = ObjectKey::new("dir-suspect-recovery-key");
    let route = make_route(&key, runtime.clone());
    assert!(
        directory
            .compare_and_swap_object_route(&lease, &key, None, Some(&route))
            .unwrap()
            .applied
    );

    // Activate stale empty filter -> contains returns false, route stays retained.
    update_readable_filter(&namespace, Some(BTreeSet::new()));
    assert!(!directory.contains_object_route(&lease, &key).unwrap());
    assert_eq!(
        directory.get_object_route(&lease, &key).unwrap(),
        Some(route.clone())
    );

    // Disable filter -> immediately returns true and clears suspect status.
    update_readable_filter(&namespace, None);
    assert!(directory.contains_object_route(&lease, &key).unwrap());

    // Concurrent probes while filter flips between None, empty, and live owner.
    let dir_a = directory.clone();
    let dir_b = directory.clone();
    let lease_a = lease.clone();
    let lease_b = lease.clone();
    let key_a = key.clone();
    let key_b = key.clone();
    let ns_flip = namespace.clone();
    let owner_set = BTreeSet::from([runtime.clone()]);

    let flipper = std::thread::spawn(move || {
        for i in 0..200 {
            match i % 3 {
                0 => update_readable_filter(&ns_flip, Some(BTreeSet::new())),
                1 => update_readable_filter(&ns_flip, None),
                _ => update_readable_filter(&ns_flip, Some(owner_set.clone())),
            }
        }
        update_readable_filter(&ns_flip, None);
    });
    let probe_a = std::thread::spawn(move || {
        for _ in 0..200 {
            let _ = dir_a.contains_object_route(&lease_a, &key_a).unwrap();
        }
    });
    let probe_b = std::thread::spawn(move || {
        for _ in 0..200 {
            let _ = dir_b.contains_object_route(&lease_b, &key_b).unwrap();
        }
    });
    flipper.join().unwrap();
    probe_a.join().unwrap();
    probe_b.join().unwrap();

    // After settling with filter disabled (and with live owner), route must still exist.
    assert!(directory.contains_object_route(&lease, &key).unwrap());
    update_readable_filter(&namespace, Some(BTreeSet::from([runtime])));
    assert!(directory.contains_object_route(&lease, &key).unwrap());
    assert_eq!(
        directory.get_object_route(&lease, &key).unwrap(),
        Some(route)
    );
    update_readable_filter(&namespace, None);

    emit_pass("route::case_route_directory_filter_recovery_and_concurrent_flips");
}
