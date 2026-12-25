use std::collections::BTreeSet;

use mooncake_store_authority::LocalRouteTable;
use mooncake_store_core::{
    ClientEpoch, ClientRuntimeId, ColdBackingReplica, ColdBackingRoute, ColdBackingState,
    CompatibilityDescriptor, NofBackingRoute, ObjectKey, ObjectRoute, ObjectStoragePolicy,
    ReplicaRoute, ReplicaTier, RouteState, RouteVersion, SegmentName,
};

fn emit_pass(case_name: &str) {
    let nonce = std::env::var("VERIFIER_NONCE").expect("VERIFIER_NONCE must be set");
    println!("VERIFIER_PASS:{nonce}:{case_name}");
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
        replicas: vec![ReplicaRoute {
            owner: ClientRuntimeId::new(owner, ClientEpoch(epoch)),
            segment_name: SegmentName::new("seg-default"),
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
        checksum: None,
        state,
        replicas: vec![ColdBackingReplica {
            owner: ClientRuntimeId::new(cold_replica, ClientEpoch(1)),
            cold_tier_id: "ssd-tier-replica".into(),
            object_locator: format!("cold://{}/replica", key.0),
        }],
    });
    route
}

fn push_suspect_pressure(
    table: &mut LocalRouteTable,
    prefix: &str,
    count: usize,
    each_bytes: usize,
    readable: &BTreeSet<ClientRuntimeId>,
) {
    for idx in 0..count {
        let pkey = ObjectKey::new(format!("{prefix}-{idx}"));
        let proute = make_sized_route(&pkey, &format!("{prefix}-owner-{idx}"), 1, 1, each_bytes);
        table.replace(&pkey, Some(&proute));
        let res = table.contains_and_evict_unreadable(std::slice::from_ref(&pkey), readable);
        assert_eq!(res, vec![false]);
    }
}

#[test]
fn case_stale_probe_retains_route_and_cas_conflict() {
    let mut table = LocalRouteTable::default();
    let key = ObjectKey::new("stale-retain-key");
    let route = make_route(&key, "live-owner", 1, 1);
    table.replace(&key, Some(&route));

    // Repeated existence probes under an empty readable set must return false
    // while retaining the route and blocking create-if-absent CAS.
    for _ in 0..4 {
        assert_eq!(
            table.contains_and_evict_unreadable(std::slice::from_ref(&key), &BTreeSet::new()),
            vec![false]
        );
        assert_eq!(table.get(&key), Some(route.clone()));
        assert_eq!(table.delete_marker(&key), None);
        assert!(
            !table
                .compare_and_swap(&key, None, Some(&route))
                .applied
        );
    }

    // Once membership recovers, existence check immediately returns true.
    let recovered = BTreeSet::from([route.replicas[0].owner.clone()]);
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key), &recovered),
        vec![true]
    );
    assert_eq!(table.get(&key), Some(route));
    assert_eq!(table.delete_marker(&key), None);
    emit_pass("authority::case_stale_probe_retains_route_and_cas_conflict");
}

#[test]
fn case_bounded_fifo_evicts_oldest_with_delete_marker_and_non_renewing() {
    let mut table = LocalRouteTable::default();
    let chunk_bytes = 4 * 1024 * 1024; // 4 MiB raw per route
    let k0 = ObjectKey::new("fifo-oldest");
    let k1 = ObjectKey::new("fifo-second");
    let r0 = make_sized_route(&k0, "fifo-owner-0", 1, 2, chunk_bytes);
    let r1 = make_sized_route(&k1, "fifo-owner-1", 1, 2, chunk_bytes);
    table.replace(&k0, Some(&r0));
    table.replace(&k1, Some(&r1));

    // Probe k0 then k1 so k0 is older in the suspect FIFO.
    assert_eq!(
        table.contains_and_evict_unreadable(&[k0.clone(), k1.clone()], &BTreeSet::new()),
        vec![false, false]
    );
    assert!(table.get(&k0).is_some());
    assert!(table.get(&k1).is_some());

    // Repeated failed probes, stale lower-version mirrors, and identical mirrors
    // must NOT renew k0's FIFO position behind k1.
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&k0), &BTreeSet::new()),
        vec![false]
    );
    let r0_stale = make_sized_route(&k0, "fifo-owner-0", 1, 1, chunk_bytes);
    table.replace(&k0, Some(&r0_stale));
    table.replace(&k0, Some(&r0));
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&k0), &BTreeSet::new()),
        vec![false]
    );

    // Push additional ~4 MiB unreadable routes one by one until either k0 or k1
    // is evicted. 80 routes = 320 MiB raw, comfortably exceeding the 128 MiB budget
    // under any reasonable byte-accounting formula.
    let mut evicted_first: Option<&str> = None;
    let empty = BTreeSet::new();
    for idx in 0..80 {
        let pkey = ObjectKey::new(format!("fifo-pressure-{idx}"));
        let proute = make_sized_route(&pkey, &format!("p-owner-{idx}"), 1, 1, chunk_bytes);
        table.replace(&pkey, Some(&proute));
        assert_eq!(
            table.contains_and_evict_unreadable(std::slice::from_ref(&pkey), &empty),
            vec![false]
        );
        let k0_live = table.get(&k0).is_some();
        let k1_live = table.get(&k1).is_some();
        if !k0_live || !k1_live {
            if !k0_live && k1_live {
                evicted_first = Some("k0");
            } else if k0_live && !k1_live {
                evicted_first = Some("k1");
            } else {
                evicted_first = Some("both");
            }
            break;
        }
    }

    assert_eq!(
        evicted_first,
        Some("k0"),
        "expected k0 to be evicted before k1 under suspect budget pressure"
    );
    assert_eq!(
        table.delete_marker(&k0),
        Some(RouteVersion(2)),
        "evicted suspect route must record its version via the existing delete-marker path"
    );
    assert!(table.get(&k1).is_some());

    // Push further pressure and confirm retained route count remains bounded.
    push_suspect_pressure(&mut table, "fifo-extra", 40, chunk_bytes, &empty);
    assert!(
        table.list_routes().len() <= 50,
        "suspect retention must stay bounded under sustained churn, got {} routes",
        table.list_routes().len()
    );
    emit_pass("authority::case_bounded_fifo_evicts_oldest_with_delete_marker_and_non_renewing");
}

#[test]
fn case_eviction_rechecks_recovered_membership_and_updated_version() {
    let chunk_bytes = 4 * 1024 * 1024;
    let empty = BTreeSet::new();

    // Part A: membership recovers before the oldest suspect reaches eviction.
    let mut table_a = LocalRouteTable::default();
    let k_rec = ObjectKey::new("recheck-recovered");
    let r_rec = make_sized_route(&k_rec, "owner-rec", 1, 1, chunk_bytes);
    table_a.replace(&k_rec, Some(&r_rec));
    assert_eq!(
        table_a.contains_and_evict_unreadable(std::slice::from_ref(&k_rec), &empty),
        vec![false]
    );
    let readable_rec = BTreeSet::from([r_rec.replicas[0].owner.clone()]);
    push_suspect_pressure(&mut table_a, "rec-press", 60, chunk_bytes, &readable_rec);
    assert!(
        table_a.get(&k_rec).is_some(),
        "eviction must recheck current sampled membership and preserve recovered routes"
    );
    assert_eq!(table_a.delete_marker(&k_rec), None);

    // Part B: route version advances before eviction; stale suspect version must not evict v2.
    let mut table_b = LocalRouteTable::default();
    let k_ver = ObjectKey::new("recheck-version");
    let r_v1 = make_sized_route(&k_ver, "owner-ver", 1, 1, chunk_bytes);
    let r_v2 = make_sized_route(&k_ver, "owner-ver", 1, 2, chunk_bytes);
    table_b.replace(&k_ver, Some(&r_v1));
    assert_eq!(
        table_b.contains_and_evict_unreadable(std::slice::from_ref(&k_ver), &empty),
        vec![false]
    );
    assert!(
        table_b
            .compare_and_swap(&k_ver, Some(RouteVersion(1)), Some(&r_v2))
            .applied
    );
    push_suspect_pressure(&mut table_b, "ver-press", 60, chunk_bytes, &empty);
    assert_eq!(
        table_b.get(&k_ver).map(|r| r.version),
        Some(RouteVersion(2)),
        "stale v1 suspect entry must not evict updated v2 route"
    );
    emit_pass("authority::case_eviction_rechecks_recovered_membership_and_updated_version");
}

#[test]
fn case_cold_backing_successor_epoch_and_hot_exact_epoch() {
    let chunk_bytes = 4 * 1024 * 1024;
    let empty = BTreeSet::new();

    // 1. Materialized cold backing: successor epoch (epoch 2) of cold primary or
    //    cold replica is readable and preserved under pressure; older epoch (0) is not.
    let key_cold = ObjectKey::new("cold-successor");
    let route_cold = make_cold_route(
        &key_cold,
        "hot-owner",
        "cold-primary",
        "cold-replica",
        ColdBackingState::Materialized,
    );
    let mut table = LocalRouteTable::default();
    table.replace(&key_cold, Some(&route_cold));

    let primary_successor = BTreeSet::from([ClientRuntimeId::new("cold-primary", ClientEpoch(2))]);
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key_cold), &primary_successor),
        vec![true]
    );
    let replica_successor = BTreeSet::from([ClientRuntimeId::new("cold-replica", ClientEpoch(3))]);
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key_cold), &replica_successor),
        vec![true]
    );
    let older_primary = BTreeSet::from([ClientRuntimeId::new("cold-primary", ClientEpoch(0))]);
    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key_cold), &older_primary),
        vec![false]
    );
    // Still retained under budget, and preserved when pressure runs with successor readable.
    assert!(table.get(&key_cold).is_some());
    push_suspect_pressure(&mut table, "cold-ok", 60, chunk_bytes, &primary_successor);
    assert!(table.get(&key_cold).is_some());

    // 2. Materialized cold backing with NO readable owners enters FIFO and evicts under pressure.
    let mut table_unreadable_cold = LocalRouteTable::default();
    let key_cold_dead = ObjectKey::new("cold-dead");
    let route_cold_dead = make_cold_route(
        &key_cold_dead,
        "hot-dead",
        "cold-primary-dead",
        "cold-replica-dead",
        ColdBackingState::Materialized,
    );
    table_unreadable_cold.replace(&key_cold_dead, Some(&route_cold_dead));
    assert_eq!(
        table_unreadable_cold.contains_and_evict_unreadable(
            std::slice::from_ref(&key_cold_dead),
            &empty
        ),
        vec![false]
    );
    assert!(table_unreadable_cold.get(&key_cold_dead).is_some());
    push_suspect_pressure(&mut table_unreadable_cold, "cold-dead-p", 60, chunk_bytes, &empty);
    assert!(table_unreadable_cold.get(&key_cold_dead).is_none());
    assert_eq!(
        table_unreadable_cold.delete_marker(&key_cold_dead),
        Some(RouteVersion(1))
    );

    // 3. Hot-only replica requires EXACT epoch (successor epoch is NOT readable).
    let mut table_hot = LocalRouteTable::default();
    let key_hot = ObjectKey::new("hot-exact-epoch");
    let route_hot = make_route(&key_hot, "hot-only-owner", 1, 1);
    table_hot.replace(&key_hot, Some(&route_hot));
    let hot_successor = BTreeSet::from([ClientRuntimeId::new("hot-only-owner", ClientEpoch(2))]);
    assert_eq!(
        table_hot.contains_and_evict_unreadable(std::slice::from_ref(&key_hot), &hot_successor),
        vec![false]
    );
    push_suspect_pressure(&mut table_hot, "hot-p", 60, chunk_bytes, &hot_successor);
    assert!(table_hot.get(&key_hot).is_none());

    // 4. PendingOffload / PendingDelete cold backing is NOT readable without a readable hot replica.
    for state in [
        ColdBackingState::PendingOffload,
        ColdBackingState::PendingDelete,
    ] {
        let mut table_pending = LocalRouteTable::default();
        let kp = ObjectKey::new(format!("pending-{state:?}"));
        let rp = make_cold_route(&kp, "hot-p", "cold-p", "cold-r", state);
        table_pending.replace(&kp, Some(&rp));
        let cold_owner_set = BTreeSet::from([ClientRuntimeId::new("cold-p", ClientEpoch(1))]);
        assert_eq!(
            table_pending.contains_and_evict_unreadable(std::slice::from_ref(&kp), &cold_owner_set),
            vec![false]
        );
        push_suspect_pressure(&mut table_pending, "pend-p", 60, chunk_bytes, &cold_owner_set);
        assert!(table_pending.get(&kp).is_none());
    }

    emit_pass("authority::case_cold_backing_successor_epoch_and_hot_exact_epoch");
}

#[test]
fn case_nof_and_hard_pin_protected_under_pressure() {
    let chunk_bytes = 4 * 1024 * 1024;
    let empty = BTreeSet::new();
    let mut table = LocalRouteTable::default();

    // NoF-backed route.
    let key_nof = ObjectKey::new("nof-protected");
    let mut route_nof = make_cold_route(
        &key_nof,
        "nof-hot",
        "nof-cold",
        "nof-cold-rep",
        ColdBackingState::Materialized,
    );
    route_nof.nof_backing = Some(NofBackingRoute::from_cold(
        route_nof.cold_backing.as_ref().unwrap(),
    ));
    route_nof.cold_backing = None;
    table.replace(&key_nof, Some(&route_nof));

    // Hard-pinned route.
    let key_pin = ObjectKey::new("hard-pin-protected");
    let mut route_pin = make_route(&key_pin, "pin-hot", 1, 1);
    route_pin.storage_policy = Some(Box::new(ObjectStoragePolicy {
        with_hard_pin: true,
        ..Default::default()
    }));
    table.replace(&key_pin, Some(&route_pin));

    assert_eq!(
        table.contains_and_evict_unreadable(&[key_nof.clone(), key_pin.clone()], &empty),
        vec![false, false]
    );
    push_suspect_pressure(&mut table, "prot-press", 65, chunk_bytes, &empty);

    assert!(
        table.get(&key_nof).is_some(),
        "NoF-backed route must be protected from suspect eviction"
    );
    assert_eq!(table.delete_marker(&key_nof), None);
    assert!(
        table.get(&key_pin).is_some(),
        "hard-pinned route must be protected from suspect eviction"
    );
    assert_eq!(table.delete_marker(&key_pin), None);

    // Explicit deletion still removes hard-pinned routes.
    table.replace(&key_pin, None);
    assert!(table.get(&key_pin).is_none());
    emit_pass("authority::case_nof_and_hard_pin_protected_under_pressure");
}

#[test]
fn case_oversized_single_route_evicted_immediately() {
    let mut table = LocalRouteTable::default();
    let key = ObjectKey::new("oversized-single");
    // 140 MiB raw payload exceeds the 128 MiB per-authority suspect budget by itself.
    let route = make_sized_route(&key, "oversized-owner", 1, 1, 140 * 1024 * 1024);
    table.replace(&key, Some(&route));

    assert_eq!(
        table.contains_and_evict_unreadable(std::slice::from_ref(&key), &BTreeSet::new()),
        vec![false]
    );
    assert!(
        table.get(&key).is_none(),
        "single unreadable route exceeding 128 MiB budget must be evicted immediately"
    );
    assert_eq!(table.delete_marker(&key), Some(RouteVersion(1)));
    emit_pass("authority::case_oversized_single_route_evicted_immediately");
}
