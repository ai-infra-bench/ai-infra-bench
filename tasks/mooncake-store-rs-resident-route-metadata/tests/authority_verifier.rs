use std::collections::{BTreeMap, BTreeSet};

use mooncake_store_authority::{
    route_has_readable_replicas, LocalRouteTable, ReadableOwners, RouteGaugeSnapshot,
};
use mooncake_store_core::{
    route_reuse_identity, AllocationRouteIdentity, AllocationRouteReferenceState, ClientEpoch,
    ClientRuntimeId, ColdBackingReplica, ColdBackingRoute, ColdBackingState,
    CompatibilityDescriptor, LogicalObjectId, NamespaceScope, NofBackingRoute, ObjectKey,
    ObjectRoute, ObjectStoragePolicy, ReplicaRoute, ReplicaTier, ReuseIdentity, RouteCasRequest,
    RouteState, RouteVersion, SegmentName, StoreError, DEFAULT_QOS_TIER,
};

fn emit_pass(case_name: &str) {
    let nonce = std::env::var("VERIFIER_NONCE").expect("VERIFIER_NONCE must be set");
    println!("VERIFIER_PASS:{nonce}:{case_name}");
}

fn make_replica(owner: &str, epoch: u64, segment: &str, offset: u64, alloc_id: Option<u64>, tier: ReplicaTier) -> ReplicaRoute {
    ReplicaRoute {
        owner: ClientRuntimeId::new(owner, ClientEpoch(epoch)),
        segment_name: SegmentName::new(segment),
        allocation_id: alloc_id,
        offset: Some(offset),
        segment_offset: offset,
        length: 64,
        checksum: Some(0xdead_beef_u64.wrapping_add(offset)),
        tier,
        priority: 0,
    }
}

fn make_route(key: &ObjectKey, owner: &str, epoch: u64, version: u64) -> ObjectRoute {
    ObjectRoute {
        storage_policy: None,
        key: key.clone(),
        namespace: None,
        logical_key: None,
        canonical_key: None,
        sharing_scope: None,
        qos_tier: None,
        version: RouteVersion(version),
        state: RouteState::Active,
        compatibility: CompatibilityDescriptor::default(),
        replicas: vec![make_replica(owner, epoch, "seg-default", 0, Some(1), ReplicaTier::Dram)],
        cold_backing: None,
        nof_backing: None,
    }
}

fn make_sized_route(
    key: &ObjectKey,
    owner: &str,
    epoch: u64,
    version: u64,
    payload_bytes: usize,
) -> ObjectRoute {
    let mut route = make_route(key, owner, epoch, version);
    let half = payload_bytes / 2;
    route.qos_tier = Some("q".repeat(half));
    route.replicas[0].segment_name = SegmentName::new("s".repeat(payload_bytes - half));
    route
}

fn make_cold_route(
    key: &ObjectKey,
    hot_owner: &str,
    cold_primary: &str,
    cold_replica: &str,
    state: ColdBackingState,
) -> ObjectRoute {
    let mut route = make_route(key, hot_owner, 1, 1);
    route.cold_backing = Some(ColdBackingRoute {
        owner: ClientRuntimeId::new(cold_primary, ClientEpoch(1)),
        cold_tier_id: "ssd-tier-primary".into(),
        object_locator: format!("cold://{}/primary", key.0),
        length: 64,
        checksum: Some(42),
        state,
        replicas: vec![ColdBackingReplica {
            owner: ClientRuntimeId::new(cold_replica, ClientEpoch(1)),
            cold_tier_id: "ssd-tier-replica".into(),
            object_locator: format!("cold://{}/replica", key.0),
        }],
    });
    route
}

fn expected_gauges(routes: &[ObjectRoute]) -> RouteGaugeSnapshot {
    let mut snap = RouteGaugeSnapshot::default();
    for route in routes {
        if route.state == RouteState::Tombstone {
            continue;
        }
        let tenant = route
            .key
            .0
            .split_once("::")
            .or_else(|| route.key.0.split_once('/'))
            .map(|(t, _)| t)
            .unwrap_or("default");
        *snap.objects_by_tenant.entry(tenant.to_owned()).or_default() += 1;
        for r in &route.replicas {
            let tier = match r.tier {
                ReplicaTier::Dram => "dram",
                ReplicaTier::Nvme => "nvme",
                ReplicaTier::File => "file",
                ReplicaTier::Unknown => "unknown",
            };
            *snap
                .replicas_by_runtime
                .entry(r.owner.clone())
                .or_default()
                .entry(tier)
                .or_default() += 1;
        }
    }
    snap
}

#[test]
fn case_readable_owners_multi_epoch_semantics() {
    let empty = ReadableOwners::default();
    assert!(!empty.contains("rt-a", 0));
    assert!(!empty.contains("rt-a", 1));
    assert!(!empty.contains_at_or_after("rt-a", 0));

    let owners = ReadableOwners::from_runtimes(BTreeSet::from([
        ClientRuntimeId::new("rt-a", ClientEpoch(1)),
        ClientRuntimeId::new("rt-a", ClientEpoch(5)),
        ClientRuntimeId::new("rt-a", ClientEpoch(5)), // duplicate
        ClientRuntimeId::new("rt-b", ClientEpoch(3)),
        ClientRuntimeId::new("rt-edge", ClientEpoch(0)),
        ClientRuntimeId::new("rt-max", ClientEpoch(u64::MAX)),
    ]));

    // Exact match.
    assert!(owners.contains("rt-a", 1));
    assert!(owners.contains("rt-a", 5));
    assert!(!owners.contains("rt-a", 0));
    assert!(!owners.contains("rt-a", 2));
    assert!(!owners.contains("rt-a", 6));
    assert!(owners.contains("rt-b", 3));
    assert!(!owners.contains("rt-b", 4));
    assert!(!owners.contains("rt-unknown", 1));
    assert!(owners.contains("rt-edge", 0));
    assert!(owners.contains("rt-max", u64::MAX));

    // At-or-after match (cold backing successor semantics).
    assert!(owners.contains_at_or_after("rt-a", 0));
    assert!(owners.contains_at_or_after("rt-a", 1));
    assert!(owners.contains_at_or_after("rt-a", 3));
    assert!(owners.contains_at_or_after("rt-a", 5));
    assert!(!owners.contains_at_or_after("rt-a", 6));
    assert!(owners.contains_at_or_after("rt-b", 1));
    assert!(owners.contains_at_or_after("rt-b", 3));
    assert!(!owners.contains_at_or_after("rt-b", 4));
    assert!(!owners.contains_at_or_after("rt-unknown", 0));
    assert!(owners.contains_at_or_after("rt-max", u64::MAX));
    assert!(owners.contains_at_or_after("rt-max", u64::MAX - 1));

    // Clone independence.
    let cloned = owners.clone();
    assert!(cloned.contains("rt-a", 5));
    assert!(cloned.contains_at_or_after("rt-b", 2));
    emit_pass("authority::case_readable_owners_multi_epoch_semantics");
}

#[test]
fn case_hot_exact_epoch_vs_cold_successor_epoch() {
    let key_hot = ObjectKey::new("tenant-r::hot-only");
    let route_hot = make_route(&key_hot, "hot-node", 2, 1);

    let exact_hot = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new(
        "hot-node",
        ClientEpoch(2),
    )]));
    let newer_hot = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new(
        "hot-node",
        ClientEpoch(3),
    )]));
    let older_hot = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new(
        "hot-node",
        ClientEpoch(1),
    )]));
    assert!(route_has_readable_replicas(&route_hot, &exact_hot));
    assert!(!route_has_readable_replicas(&route_hot, &newer_hot));
    assert!(!route_has_readable_replicas(&route_hot, &older_hot));
    assert!(!route_has_readable_replicas(&route_hot, &ReadableOwners::default()));

    // Verify table containment agrees on hot exact-epoch matching.
    let mut table = LocalRouteTable::default();
    table.replace(&key_hot, Some(&route_hot));
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key_hot), &exact_hot),
        vec![true]
    );
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key_hot), &newer_hot),
        vec![false]
    );
    assert!(table.get(&key_hot).is_some()); // retained as suspect

    // Materialized cold backing: primary or replica successor epoch IS readable.
    let key_cold = ObjectKey::new("tenant-r::cold-mat");
    let route_cold = make_cold_route(
        &key_cold,
        "hot-cold",
        "cold-prim",
        "cold-rep",
        ColdBackingState::Materialized,
    );
    table.replace(&key_cold, Some(&route_cold));

    let prim_exact = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new("cold-prim", ClientEpoch(1))]));
    let prim_succ = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new("cold-prim", ClientEpoch(4))]));
    let prim_old = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new("cold-prim", ClientEpoch(0))]));
    let rep_succ = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new("cold-rep", ClientEpoch(9))]));
    let rep_old = ReadableOwners::from_runtimes(BTreeSet::from([ClientRuntimeId::new("cold-rep", ClientEpoch(0))]));

    assert!(route_has_readable_replicas(&route_cold, &prim_exact));
    assert!(route_has_readable_replicas(&route_cold, &prim_succ));
    assert!(!route_has_readable_replicas(&route_cold, &prim_old));
    assert!(route_has_readable_replicas(&route_cold, &rep_succ));
    assert!(!route_has_readable_replicas(&route_cold, &rep_old));

    assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&key_cold), &prim_succ), vec![true]);
    assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&key_cold), &rep_succ), vec![true]);
    assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&key_cold), &prim_old), vec![false]);

    // Non-materialized cold backing is NOT readable via cold owner.
    for state in [ColdBackingState::PendingOffload, ColdBackingState::PendingDelete] {
        let kp = ObjectKey::new(format!("tenant-r::cold-{state:?}"));
        let rp = make_cold_route(&kp, "hot-pend", "cold-pend-p", "cold-pend-r", state);
        table.replace(&kp, Some(&rp));
        let cold_owners = ReadableOwners::from_runtimes(BTreeSet::from([
            ClientRuntimeId::new("cold-pend-p", ClientEpoch(2)),
            ClientRuntimeId::new("cold-pend-r", ClientEpoch(2)),
        ]));
        assert!(!route_has_readable_replicas(&rp, &cold_owners));
        assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&kp), &cold_owners), vec![false]);
    }
    emit_pass("authority::case_hot_exact_epoch_vs_cold_successor_epoch");
}

#[test]
fn case_owned_value_isolation_and_identity_overrides() {
    let mut table = LocalRouteTable::default();

    // 1. Common derived identity matching tenant::logical.
    let key_common = ObjectKey::new("acme::00000000000000000000000000000042");
    let derived_scope = NamespaceScope::with_defaults(Some("acme"), None, None);
    let derived_canonical = LogicalObjectId::new(derived_scope.clone(), "00000000000000000000000000000042").canonical_key();
    let mut route_common = make_route(&key_common, "node-0", 1, 1);
    route_common.namespace = Some(derived_scope);
    route_common.logical_key = Some("00000000000000000000000000000042".into());
    route_common.canonical_key = Some(derived_canonical);
    route_common.sharing_scope = Some("acme".into());
    route_common.qos_tier = Some(DEFAULT_QOS_TIER.into());
    table.replace(&key_common, Some(&route_common));
    let mut got_common = table.get(&key_common).expect("common route present");
    assert_eq!(got_common, route_common);
    got_common.qos_tier = Some("mutated".into());
    got_common.replicas[0].length = 9999;
    got_common.compatibility.capabilities.insert("injected".into());
    assert_eq!(table.get(&key_common), Some(route_common.clone()));

    // 2. Partial identity overrides (some derived, some overridden, some None).
    let key_partial = ObjectKey::new("acme::partial-key");
    let mut route_partial = make_route(&key_partial, "node-1", 2, 3);
    route_partial.namespace = Some(NamespaceScope::new("acme", "custom-dom", "custom-set"));
    route_partial.logical_key = Some("partial-key".into());
    route_partial.canonical_key = None;
    route_partial.sharing_scope = Some("shared-team".into());
    route_partial.qos_tier = Some("gold".into());
    route_partial.key = ObjectKey::new("payload-differs-from-map-key");
    let mut caps = BTreeSet::new();
    caps.insert("cap-a".into());
    caps.insert("cap-b".into());
    route_partial.compatibility = CompatibilityDescriptor {
        capabilities: caps,
        ..CompatibilityDescriptor::default()
    };
    route_partial.storage_policy = Some(Box::new(ObjectStoragePolicy {
        with_hard_pin: true,
        group_ids: vec!["7".into(), "9".into()],
        data_type: "bf16".into(),
    }));
    route_partial.replicas = vec![
        make_replica("node-1", 2, "seg-a", 0, Some(10), ReplicaTier::Dram),
        ReplicaRoute {
            owner: ClientRuntimeId::new("node-2", ClientEpoch(3)),
            segment_name: SegmentName::new("seg-b"),
            allocation_id: None,
            offset: None,
            segment_offset: 128,
            length: 256,
            checksum: None,
            tier: ReplicaTier::Nvme,
            priority: 5,
        },
        make_replica("node-3", 4, "seg-c", 512, Some(12), ReplicaTier::File),
        make_replica("node-4", 5, "seg-d", 1024, None, ReplicaTier::Unknown),
    ];
    let mut cold = make_cold_route(&key_partial, "node-1", "cp", "cr", ColdBackingState::Materialized)
        .cold_backing
        .unwrap();
    cold.checksum = None;
    route_partial.cold_backing = Some(cold.clone());
    route_partial.nof_backing = Some(NofBackingRoute::from_cold(&cold));

    table.replace(&key_partial, Some(&route_partial));
    let mut got_partial = table.get(&key_partial).expect("partial route present");
    assert_eq!(got_partial, route_partial);
    got_partial.key = ObjectKey::new("tampered");
    got_partial.namespace = None;
    got_partial.replicas.clear();
    got_partial.cold_backing = None;
    got_partial.nof_backing = None;
    assert_eq!(table.get(&key_partial), Some(route_partial.clone()));

    // 3. Empty replicas route + no `::` delimiter key.
    let key_empty = ObjectKey::new("plain-key-without-delim");
    let mut route_empty = make_route(&key_empty, "x", 1, 1);
    route_empty.replicas.clear();
    table.replace(&key_empty, Some(&route_empty));
    assert_eq!(table.get(&key_empty), Some(route_empty.clone()));

    // 4. get_many, get_record, list_routes all return owned exact values.
    let many = table.get_many(&[key_common.clone(), key_partial.clone(), ObjectKey::new("missing")]);
    assert_eq!(many, vec![Some(route_common), Some(route_partial.clone()), None]);
    assert_eq!(table.get_record(&key_partial).route, Some(route_partial));
    assert_eq!(table.list_routes().len(), 3);
    emit_pass("authority::case_owned_value_isolation_and_identity_overrides");
}

#[test]
fn case_gauge_snapshot_write_path_and_zero_cleanup() {
    let mut table = LocalRouteTable::default();
    let mut live: BTreeMap<String, ObjectRoute> = BTreeMap::new();
    let check = |table: &LocalRouteTable, live: &BTreeMap<String, ObjectRoute>| {
        let vals: Vec<_> = live.values().cloned().collect();
        assert_eq!(table.gauge_snapshot(), &expected_gauges(&vals));
    };

    let k1 = ObjectKey::new("t1::obj1");
    let mut r1 = make_route(&k1, "n1", 1, 1);
    // Include duplicate replica owner+tier entry to ensure multiplicity is exact.
    r1.replicas.push(make_replica("n1", 1, "seg-dup", 64, Some(2), ReplicaTier::Dram));
    table.replace(&k1, Some(&r1));
    live.insert(k1.0.clone(), r1.clone());
    check(&table, &live);

    // Version-, offset-, and checksum-only change must not drift gauges.
    let mut r1_meta = r1.clone();
    r1_meta.version = RouteVersion(2);
    r1_meta.replicas[0].segment_offset = 1024;
    r1_meta.replicas[0].checksum = Some(999);
    assert!(table.compare_and_swap(&k1, Some(RouteVersion(1)), Some(&r1_meta)).applied);
    live.insert(k1.0.clone(), r1_meta.clone());
    check(&table, &live);

    // Change tier and owner on k1 via replace_many.
    let mut r1_moved = r1_meta.clone();
    r1_moved.version = RouteVersion(3);
    r1_moved.replicas = vec![
        make_replica("n2", 2, "seg-nvme", 0, Some(3), ReplicaTier::Nvme),
        make_replica("n3", 1, "seg-file", 0, Some(4), ReplicaTier::File),
    ];
    let k2 = ObjectKey::new("t2/obj2");
    let r2 = make_route(&k2, "n2", 2, 1);
    let k3 = ObjectKey::new("bare-key");
    let mut r3 = make_route(&k3, "n4", 1, 1);
    r3.replicas[0].tier = ReplicaTier::Unknown;
    table.replace_many(&[
        RouteCasRequest { key: k1.clone(), expected: None, next: Some(r1_moved.clone()) },
        RouteCasRequest { key: k2.clone(), expected: None, next: Some(r2.clone()) },
        RouteCasRequest { key: k3.clone(), expected: None, next: Some(r3.clone()) },
    ]);
    live.insert(k1.0.clone(), r1_moved);
    live.insert(k2.0.clone(), r2.clone());
    live.insert(k3.0.clone(), r3);
    check(&table, &live);

    // Tombstone removes k2 from gauges.
    let mut tomb = r2.clone();
    tomb.version = RouteVersion(2);
    tomb.state = RouteState::Tombstone;
    table.replace(&k2, Some(&tomb));
    live.remove(&k2.0);
    check(&table, &live);

    // Drain k1 and k3 via CAS delete and replace(None).
    assert!(table.compare_and_swap(&k1, Some(RouteVersion(3)), None).applied);
    live.remove(&k1.0);
    check(&table, &live);
    table.replace(&k3, None);
    table.replace(&k3, None); // double delete is a no-op
    live.remove(&k3.0);
    check(&table, &live);

    // All empty tenant/runtime/tier maps must be removed.
    assert_eq!(table.gauge_snapshot(), &RouteGaugeSnapshot::default());
    assert!(table.gauge_snapshot().objects_by_tenant.is_empty());
    assert!(table.gauge_snapshot().replicas_by_runtime.is_empty());
    emit_pass("authority::case_gauge_snapshot_write_path_and_zero_cleanup");
}

#[test]
fn case_allocation_refs_shared_start_conflict_and_shrink() {
    let mut table = LocalRouteTable::default();
    let k1 = ObjectKey::new("alloc::r1");
    let mut r1 = make_route(&k1, "alloc-node", 1, 1);
    r1.replicas = vec![
        make_replica("alloc-node", 1, "seg-x", 0, Some(10), ReplicaTier::Dram),
        make_replica("alloc-node", 1, "seg-x", 64, Some(20), ReplicaTier::Dram),
        make_replica("alloc-node", 1, "seg-x", 128, Some(30), ReplicaTier::Dram),
    ];
    table.replace(&k1, Some(&r1));

    let id1 = AllocationRouteIdentity {
        owner: ClientRuntimeId::new("alloc-node", ClientEpoch(1)),
        segment_name: SegmentName::new("seg-x"),
        offset_bytes: 0,
        length_bytes: 64,
        allocation_id: 10,
    };
    let id_bad_zero = AllocationRouteIdentity { allocation_id: 0, ..id1.clone() };
    let id_bad_len = AllocationRouteIdentity { length_bytes: 128, ..id1.clone() };
    let id_bad_alloc = AllocationRouteIdentity { allocation_id: 99, ..id1.clone() };
    let id_absent = AllocationRouteIdentity { offset_bytes: 9999, ..id1.clone() };

    let states = table
        .allocation_route_references(&[id1.clone(), id_bad_zero, id_bad_len, id_bad_alloc, id_absent])
        .unwrap();
    assert_eq!(
        states,
        vec![
            AllocationRouteReferenceState::Exact,
            AllocationRouteReferenceState::Conflict,
            AllocationRouteReferenceState::Conflict,
            AllocationRouteReferenceState::Conflict,
            AllocationRouteReferenceState::Absent,
        ]
    );
    let keys = table.allocation_route_reference_keys(std::slice::from_ref(&id1)).unwrap();
    assert_eq!(keys[0].state, AllocationRouteReferenceState::Exact);
    assert_eq!(keys[0].route_key, Some(k1.clone()));

    // Second exact route sharing start offset 0: `allocation_route_references`
    // stays Exact (both match), while `allocation_route_reference_keys` reports
    // Conflict because two Active routes share one physical start.
    let k2 = ObjectKey::new("alloc::r2");
    let mut r2 = make_route(&k2, "alloc-node", 1, 1);
    r2.replicas = vec![make_replica("alloc-node", 1, "seg-x", 0, Some(10), ReplicaTier::Dram)];
    table.replace(&k2, Some(&r2));
    assert_eq!(
        table.allocation_route_references(std::slice::from_ref(&id1)).unwrap(),
        vec![AllocationRouteReferenceState::Exact]
    );
    assert_eq!(
        table.allocation_route_reference_keys(std::slice::from_ref(&id1)).unwrap()[0].state,
        AllocationRouteReferenceState::Conflict
    );

    // Marking k2 as Deleting hides it from allocation_route_reference_keys only.
    let mut r2_del = r2.clone();
    r2_del.state = RouteState::Deleting;
    table.replace(&k2, Some(&r2_del));
    let ref_keys_del = table.allocation_route_reference_keys(std::slice::from_ref(&id1)).unwrap();
    assert_eq!(ref_keys_del[0].state, AllocationRouteReferenceState::Exact);
    assert_eq!(ref_keys_del[0].route_key, Some(k1.clone()));

    // Remove k2 -> slot shrinks cleanly back to k1 Exact.
    table.replace(&k2, None);
    let ref_after = table.allocation_route_reference_keys(std::slice::from_ref(&id1)).unwrap();
    assert_eq!(ref_after[0].state, AllocationRouteReferenceState::Exact);
    assert_eq!(ref_after[0].route_key, Some(k1.clone()));

    // Remove k1 -> Absent.
    table.replace(&k1, None);
    assert_eq!(
        table.allocation_route_references(std::slice::from_ref(&id1)).unwrap(),
        vec![AllocationRouteReferenceState::Absent]
    );
    emit_pass("authority::case_allocation_refs_shared_start_conflict_and_shrink");
}

#[test]
fn case_scope_and_reuse_candidates_exact_matching() {
    let mut table = LocalRouteTable::default();
    let scope_a = NamespaceScope::new("tenant-a", "dom", "set");
    let scope_b = NamespaceScope::new("tenant-a", "dom", "other");

    let k1 = ObjectKey::new("tenant-a::obj-1");
    let mut r1 = make_route(&k1, "node-a", 1, 1);
    r1.namespace = Some(scope_a.clone());
    r1.logical_key = Some("shared-logical".into());
    let reuse1 = route_reuse_identity(&r1).unwrap();

    let k2 = ObjectKey::new("tenant-a::obj-2");
    let mut r2 = make_route(&k2, "node-b", 1, 1);
    r2.namespace = Some(scope_a.clone());
    r2.logical_key = Some("shared-logical".into());
    assert_eq!(route_reuse_identity(&r2).unwrap(), reuse1);

    let k3 = ObjectKey::new("tenant-a::obj-3");
    let mut r3 = make_route(&k3, "node-c", 1, 1);
    r3.namespace = Some(scope_b.clone());
    r3.logical_key = Some("shared-logical".into());

    // Delimiter-boundary collision probes: ("ab", "c", "de", "f") vs ("a", "bc", "de", "f") vs ("ab", "c", "d", "ef").
    let ck_a = ObjectKey::new("k-delim-1");
    let mut rc_a = make_route(&ck_a, "node-d", 1, 1);
    rc_a.namespace = Some(NamespaceScope::new("ab", "c", "s"));
    rc_a.logical_key = Some("lk".into());
    rc_a.sharing_scope = Some("de".into());
    rc_a.canonical_key = Some("f".into());

    let ck_b = ObjectKey::new("k-delim-2");
    let mut rc_b = make_route(&ck_b, "node-d", 1, 1);
    rc_b.namespace = Some(NamespaceScope::new("a", "bc", "s"));
    rc_b.logical_key = Some("lk".into());
    rc_b.sharing_scope = Some("de".into());
    rc_b.canonical_key = Some("f".into());

    let ck_c = ObjectKey::new("k-delim-3");
    let mut rc_c = make_route(&ck_c, "node-d", 1, 1);
    rc_c.namespace = Some(NamespaceScope::new("ab", "c", "s"));
    rc_c.logical_key = Some("lk".into());
    rc_c.sharing_scope = Some("d".into());
    rc_c.canonical_key = Some("ef".into());

    for r in [&r1, &r2, &r3, &rc_a, &rc_b, &rc_c] {
        table.replace(&r.key, Some(r));
    }

    let mut in_scope_a: Vec<_> = table.list_in_scope(&scope_a).into_iter().map(|r| r.key.0).collect();
    in_scope_a.sort();
    assert_eq!(in_scope_a, vec!["tenant-a::obj-1", "tenant-a::obj-2"]);

    let mut candidates: Vec<_> = table.list_reuse_candidates(&reuse1).into_iter().map(|r| r.key.0).collect();
    candidates.sort();
    assert_eq!(candidates, vec!["tenant-a::obj-1", "tenant-a::obj-2"]);

    // Verify exact delimiter-separated reuse matching.
    let target_reuse = ReuseIdentity::new("ab", "c", "de", "f");
    assert_eq!(route_reuse_identity(&rc_a).unwrap(), target_reuse);
    assert_ne!(route_reuse_identity(&rc_b).unwrap(), target_reuse);
    assert_ne!(route_reuse_identity(&rc_c).unwrap(), target_reuse);
    let found_delim: Vec<_> = table.list_reuse_candidates(&target_reuse).into_iter().map(|r| r.key.0).collect();
    assert_eq!(found_delim, vec!["k-delim-1"]);

    // Remove r2 -> reuse1 shrinks cleanly back to k1 only.
    table.replace(&k2, None);
    assert_eq!(
        table.list_reuse_candidates(&reuse1).into_iter().map(|r| r.key.0).collect::<Vec<_>>(),
        vec!["tenant-a::obj-1"]
    );

    // Update r1's canonical key -> leaves old reuse index and enters new one.
    let mut r1_moved = r1.clone();
    r1_moved.version = RouteVersion(2);
    r1_moved.canonical_key = Some("moved-canonical".into());
    let new_reuse = route_reuse_identity(&r1_moved).unwrap();
    table.replace(&k1, Some(&r1_moved));
    assert!(table.list_reuse_candidates(&reuse1).is_empty());
    assert_eq!(
        table.list_reuse_candidates(&new_reuse).into_iter().map(|r| r.key.0).collect::<Vec<_>>(),
        vec!["tenant-a::obj-1"]
    );

    emit_pass("authority::case_scope_and_reuse_candidates_exact_matching");
}

#[test]
fn case_owner_page_order_and_monotonic_epoch_across_reuse() {
    let owner = ClientRuntimeId::new("paged-owner", ClientEpoch(7));
    let mut table = LocalRouteTable::default();
    let mut keys = Vec::new();
    for idx in 0..5 {
        let key = ObjectKey::new(format!("tenant-p::logical-{idx}"));
        let mut route = make_route(&key, "paged-owner", 7, 1);
        route.logical_key = Some(format!("logical-{idx}"));
        route.canonical_key = Some(format!("canonical-{idx}"));
        table.replace(&key, Some(&route));
        keys.push(key);
    }

    let p1 = table.list_by_replica_owner_page_at_epoch(&owner, None, 2, None).unwrap();
    assert_eq!(
        p1.routes.iter().map(|r| r.key.0.as_str()).collect::<Vec<_>>(),
        vec!["tenant-p::logical-0", "tenant-p::logical-1"]
    );
    let epoch1 = p1.snapshot_epoch.expect("page must return snapshot epoch");
    let cursor1 = p1.next_cursor.clone().expect("page must return continuation cursor");

    let p2 = table.list_by_replica_owner_page_at_epoch(&owner, Some(&cursor1), 2, Some(epoch1)).unwrap();
    assert_eq!(
        p2.routes.iter().map(|r| r.key.0.as_str()).collect::<Vec<_>>(),
        vec!["tenant-p::logical-2", "tenant-p::logical-3"]
    );
    let cursor2 = p2.next_cursor.clone().expect("second page cursor");

    let p3 = table.list_by_replica_owner_page_at_epoch(&owner, Some(&cursor2), 2, Some(epoch1)).unwrap();
    assert_eq!(
        p3.routes.iter().map(|r| r.key.0.as_str()).collect::<Vec<_>>(),
        vec!["tenant-p::logical-4"]
    );
    assert!(p3.next_cursor.is_none());

    // Drain EVERY route for `owner`.
    for key in &keys {
        table.replace(key, None);
    }
    assert!(table.list_by_replica_owner_page(&owner, None, 10).routes.is_empty());

    // Re-populate `owner` with brand new keys. Epoch MUST advance monotonically so
    // the old cursor/epoch cannot silently resume against the new generation.
    let nk1 = ObjectKey::new("tenant-p::new-a");
    let nk2 = ObjectKey::new("tenant-p::new-b");
    table.replace(&nk1, Some(&make_route(&nk1, "paged-owner", 7, 1)));
    table.replace(&nk2, Some(&make_route(&nk2, "paged-owner", 7, 1)));
    let fresh = table.list_by_replica_owner_page_at_epoch(&owner, None, 1, None).unwrap();
    let fresh_epoch = fresh.snapshot_epoch.expect("fresh epoch");
    assert!(
        fresh_epoch > epoch1,
        "owner snapshot epoch must stay strictly monotonic across drain and reuse ({fresh_epoch} <= {epoch1})"
    );
    let stale_resume = table.list_by_replica_owner_page_at_epoch(&owner, Some(&cursor1), 1, Some(epoch1));
    assert!(
        matches!(stale_resume, Err(StoreError::StaleEpoch(_))),
        "old cursor with old epoch must be rejected with StaleEpoch after owner reuse"
    );
    emit_pass("authority::case_owner_page_order_and_monotonic_epoch_across_reuse");
}

#[test]
fn case_suspect_fifo_delete_marker_and_protection() {
    let chunk = 4 * 1024 * 1024;
    let empty = ReadableOwners::default();
    let mut table = LocalRouteTable::default();

    let k0 = ObjectKey::new("sf::oldest");
    let k1 = ObjectKey::new("sf::second");
    let k_pin = ObjectKey::new("sf::pinned");
    let k_nof = ObjectKey::new("sf::nof");
    let k_tomb = ObjectKey::new("sf::tomb");

    let r0 = make_sized_route(&k0, "sf-owner-0", 1, 2, chunk);
    let r1 = make_sized_route(&k1, "sf-owner-1", 1, 2, chunk);
    let mut r_pin = make_sized_route(&k_pin, "sf-owner-p", 1, 1, chunk);
    r_pin.storage_policy = Some(Box::new(ObjectStoragePolicy { with_hard_pin: true, ..Default::default() }));
    let mut r_nof = make_sized_route(&k_nof, "sf-owner-n", 1, 1, chunk);
    let cold = make_cold_route(&k_nof, "sf-owner-n", "c-p", "c-r", ColdBackingState::Materialized).cold_backing.unwrap();
    r_nof.nof_backing = Some(NofBackingRoute::from_cold(&cold));

    table.replace(&k0, Some(&r0));
    table.replace(&k1, Some(&r1));
    table.replace(&k_pin, Some(&r_pin));
    table.replace(&k_nof, Some(&r_nof));

    // Tombstone without a live route must not leave a resident record.
    let mut tomb = make_route(&k_tomb, "sf-tomb", 1, 9);
    tomb.state = RouteState::Tombstone;
    table.replace(&k_tomb, Some(&tomb));
    assert!(table.get(&k_tomb).is_none());
    assert_eq!(table.delete_marker(&k_tomb), Some(RouteVersion(9)));

    assert_eq!(
        table.contains_and_evict_unreadable(&[k0.clone(), k1.clone(), k_pin.clone(), k_nof.clone()], &empty),
        vec![false, false, false, false]
    );
    // Repeated failed probe + identical mirror must not renew k0 behind k1.
    assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&k0), &empty), vec![false]);
    table.replace(&k0, Some(&r0));
    assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&k0), &empty), vec![false]);
    // Create-if-absent CAS must still see retained suspect route.
    assert!(!table.compare_and_swap(&k0, None, Some(&r0)).applied);

    // Apply pressure until k0 or k1 evicts.
    let mut evicted_first = None;
    for idx in 0..80 {
        let pk = ObjectKey::new(format!("sf::press-{idx}"));
        let pr = make_sized_route(&pk, &format!("sf-p-{idx}"), 1, 1, chunk);
        table.replace(&pk, Some(&pr));
        assert_eq!(table.contains_and_evict_unreadable(std::slice::from_ref(&pk), &empty), vec![false]);
        let l0 = table.get(&k0).is_some();
        let l1 = table.get(&k1).is_some();
        if !l0 || !l1 {
            evicted_first = Some((l0, l1));
            break;
        }
    }
    assert_eq!(evicted_first, Some((false, true)), "oldest suspect k0 must evict before k1");
    assert_eq!(table.delete_marker(&k0), Some(RouteVersion(2)));
    assert!(table.get(&k_pin).is_some());
    assert!(table.get(&k_nof).is_some());

    // Explicit delete still removes hard-pinned route.
    table.replace(&k_pin, None);
    assert!(table.get(&k_pin).is_none());
    emit_pass("authority::case_suspect_fifo_delete_marker_and_protection");
}
