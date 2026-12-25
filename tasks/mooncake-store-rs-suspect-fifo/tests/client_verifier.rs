use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use mooncake_store_client::{
    LocalMemoryConfig, MooncakeCompatibilityFacade, ObjectRef, StoreClientBuilder,
};
use mooncake_store_core::{ClientLifecycleState, MetadataBackend};
use mooncake_store_rs_metadata::InMemoryMetadataBackend;
use mooncake_store_test_utils::fixtures::test_future_expiry_ms;
use mooncake_store_test_utils::transport::TestTransport;

fn emit_pass(case_name: &str) {
    let nonce = std::env::var("VERIFIER_NONCE").expect("VERIFIER_NONCE must be set");
    println!("VERIFIER_PASS:{nonce}:{case_name}");
}

fn storage_config() -> LocalMemoryConfig {
    LocalMemoryConfig::new()
        .numa_aware(false)
        .storage_bytes(4096)
        .scratch_bytes(4096)
        .reclaim_grace_ms(0)
        .eviction_poll_interval(Duration::ZERO)
}

#[test]
fn case_client_single_and_batch_stale_snapshot_recovery() {
    for batch in [false, true] {
        let metadata = Arc::new(InMemoryMetadataBackend::new());
        let label = if batch { "batch" } else { "single" };
        let store = StoreClientBuilder::new(metadata.clone(), format!("verifier-stale-{label}"))
            .label("route_ephemeral", "false")
            .state(ClientLifecycleState::Active)
            .live_client_sync_interval(Duration::ZERO)
            .transport(Arc::new(TestTransport::new(&format!(
                "verifier-seg-{label}"
            ))))
            .local_memory(storage_config())
            .build(test_future_expiry_ms())
            .expect("store build should succeed");
        store.register_local_memory().unwrap();

        let key = format!("verifier-stale-key-{label}");
        let payload = b"written-before-stale-membership-probe";
        let initial_route = store.put(&key, payload).expect("put should succeed");
        assert_eq!(store.get(&key).unwrap(), payload);
        assert!(store.is_exist(&key).unwrap());

        let namespace = metadata.route_namespace();
        // Simulate a stale readable-membership snapshot missing the live writer.
        mooncake_store_route::update_readable_filter(&namespace, Some(BTreeSet::new()));
        for _ in 0..3 {
            if batch {
                assert_eq!(
                    store.batch_is_exist(&[ObjectRef::new(&key)]).unwrap(),
                    vec![false]
                );
            } else {
                assert!(!store.is_exist(&key).unwrap());
            }
        }

        // Recover membership snapshot -> route must immediately be visible and readable.
        mooncake_store_route::update_readable_filter(
            &namespace,
            Some(BTreeSet::from([store.runtime_id().clone()])),
        );
        assert!(
            store.is_exist(&key).unwrap(),
            "stale snapshot must not delete a live object's route ({label})"
        );
        assert_eq!(
            store.batch_is_exist(&[ObjectRef::new(&key)]).unwrap(),
            vec![true]
        );
        assert_eq!(store.query_route(&key).unwrap().unwrap(), initial_route);
        assert_eq!(store.get(&key).unwrap(), payload);
        mooncake_store_route::update_readable_filter(&namespace, None);
    }
    emit_pass("client::case_client_single_and_batch_stale_snapshot_recovery");
}

#[test]
fn case_client_filter_disabled_preserves_create_conflict_and_explicit_delete() {
    let metadata = Arc::new(InMemoryMetadataBackend::new());
    let store = StoreClientBuilder::new(metadata.clone(), "verifier-cas-delete")
        .label("route_ephemeral", "false")
        .state(ClientLifecycleState::Active)
        .live_client_sync_interval(Duration::ZERO)
        .transport(Arc::new(TestTransport::new("verifier-cas-seg")))
        .local_memory(storage_config())
        .build(test_future_expiry_ms())
        .expect("store build should succeed");
    store.register_local_memory().unwrap();

    let key = "verifier-cas-delete-key";
    let payload = b"original-payload-before-suspect";
    let initial_route = store.put(key, payload).unwrap();
    let initial_version = initial_route.version;

    let namespace = metadata.route_namespace();
    mooncake_store_route::update_readable_filter(&namespace, Some(BTreeSet::new()));
    assert!(!store.is_exist(key).unwrap());

    // Disable filter -> route recovers, CAS(None, ..) conflicts, get returns original data.
    mooncake_store_route::update_readable_filter(&namespace, None);
    assert!(store.is_exist(key).unwrap());
    assert!(
        !store
            .cas_route(key, None, Some(&initial_route))
            .unwrap()
            .applied
    );
    assert_eq!(store.get(key).unwrap(), payload);
    assert_eq!(
        store.query_route(key).unwrap().unwrap().version,
        initial_version
    );

    // Explicit deletion still removes a suspect route and bumps version floor.
    mooncake_store_route::update_readable_filter(&namespace, Some(BTreeSet::new()));
    assert!(!store.is_exist(key).unwrap());
    store.remove(key, true).unwrap();
    mooncake_store_route::update_readable_filter(&namespace, None);
    assert!(!store.is_exist(key).unwrap());

    let updated_payload = b"recreated-after-explicit-delete";
    store.put(key, updated_payload).unwrap();
    let new_route = store.query_route(key).unwrap().unwrap();
    assert!(
        new_route.version > initial_version,
        "re-put version {:?} must exceed explicitly deleted version {:?}",
        new_route.version,
        initial_version
    );
    assert_eq!(store.get(key).unwrap(), updated_payload);
    emit_pass("client::case_client_filter_disabled_preserves_create_conflict_and_explicit_delete");
}
