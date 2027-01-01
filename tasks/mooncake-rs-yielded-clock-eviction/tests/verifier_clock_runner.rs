#![allow(dead_code, unused_imports, clippy::all)]

use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::FromRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use mooncake_store_client::__verifier_clock_bridge::{
    VerifierClockEntry, VerifierEvictionPolicy, VerifierOwner, VerifierTracker,
};
use mooncake_store_client::{
    LocalMemoryConfig, MooncakeCompatibilityFacade, ReplicationPolicy, StoreClient,
    StoreClientBuilder,
};
use mooncake_store_core::{
    ClientEpoch, ClientLifecycleState, ClientRuntimeId, CompatibilityDescriptor, ObjectKey,
    ObjectRoute, ObjectStoragePolicy, ReplicaRoute, ReplicaTier, RouteState, RouteVersion,
    SegmentName,
};
use mooncake_store_rs_metadata::InMemoryMetadataBackend;
use mooncake_store_test_utils::fixtures::test_future_expiry_ms;
use mooncake_store_test_utils::transport::TestTransport;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn expected_slot_length(seed: u64, ring_id: u64, idx: usize) -> u64 {
    let mix = splitmix64(seed ^ (ring_id.wrapping_shl(40)) ^ (idx as u64));
    512u64 + ((mix & 0x0fff) << 3)
}

fn make_seeded_route(
    runtime: &ClientRuntimeId,
    key: String,
    segment: &SegmentName,
    offset: u64,
    alloc_id: Option<u64>,
    length: u64,
) -> ObjectRoute {
    ObjectRoute {
        storage_policy: None,
        key: ObjectKey::new(key),
        namespace: None,
        logical_key: None,
        canonical_key: None,
        sharing_scope: None,
        qos_tier: None,
        version: RouteVersion(1),
        state: RouteState::Active,
        compatibility: CompatibilityDescriptor::default(),
        replicas: vec![ReplicaRoute {
            owner: runtime.clone(),
            segment_name: segment.clone(),
            offset: Some(offset),
            segment_offset: offset,
            allocation_id: alloc_id,
            length,
            checksum: None,
            tier: ReplicaTier::Dram,
            priority: 0,
        }],
        cold_backing: None,
        nof_backing: None,
    }
}

fn make_test_client(name: &str, storage_bytes: usize) -> StoreClient {
    let metadata = Arc::new(InMemoryMetadataBackend::new());
    let transport = Arc::new(TestTransport::new(&format!("seg-{name}")));
    let mem = LocalMemoryConfig::new()
        .numa_aware(false)
        .storage_bytes(storage_bytes)
        .scratch_bytes(storage_bytes.max(4096))
        .alignment(1)
        .reclaim_grace_ms(0)
        .eviction_poll_interval(Duration::ZERO);
    let client = StoreClientBuilder::new(metadata, name)
        .state(ClientLifecycleState::Active)
        .label("storage", "true")
        .transport(transport)
        .local_memory(mem)
        .build(test_future_expiry_ms())
        .expect("StoreClient build should succeed");
    client
        .register_local_memory()
        .expect("register_local_memory should succeed");
    client
}

fn entry_to_json(entry: &VerifierClockEntry) -> Value {
    json!({
        "route_key": entry.route_key(),
        "segment_name": entry.segment_name(),
        "segment_offset": entry.segment_offset(),
        "allocation_id": entry.allocation_id(),
    })
}

struct ColdBenchState {
    tracker: VerifierTracker,
}

fn build_cold_bench(seed: u64, ring_size: usize) -> ColdBenchState {
    let runtime = ClientRuntimeId::new(format!("cold-bench-{seed:016x}"), ClientEpoch(1));
    let tracker = VerifierTracker::for_runtime(&runtime);
    let seg = SegmentName::new(format!("cold-seg-{seed:08x}"));
    for idx in 0..ring_size {
        let key = format!("c-{seed:016x}-{idx}");
        let len = expected_slot_length(seed, 99, idx);
        let route = make_seeded_route(
            &runtime,
            key,
            &seg,
            (idx as u64) * 4096,
            Some((idx as u64) + 1),
            len,
        );
        tracker.track_route(&route, &runtime);
    }
    ColdBenchState { tracker }
}

fn run_cold_bench_picks(state: &ColdBenchState, picks: usize, nonce: &str) -> Value {
    let mut hasher = Sha256::new();
    hasher.update(nonce.as_bytes());
    let mut evicted = 0usize;
    let mut first_key: Option<String> = None;
    let mut last_key: Option<String> = None;
    for _ in 0..picks {
        let Some(victim) = state
            .tracker
            .pick_victim(None, VerifierEvictionPolicy::Clock, 0)
        else {
            break;
        };
        let rk = victim.route_key().to_string();
        if first_key.is_none() {
            first_key = Some(rk.clone());
        }
        last_key = Some(rk.clone());
        hasher.update(rk.as_bytes());
        hasher.update(b"|");
        state.tracker.remove_id(&victim);
        evicted += 1;
    }
    let digest = format!("{:x}", hasher.finalize());
    json!({
        "evicted": evicted,
        "first_key": first_key,
        "last_key": last_key,
        "digest": digest,
    })
}

struct BenchRing {
    owner: VerifierOwner,
    keys: Vec<ObjectKey>,
    ring_id: u64,
    seed: u64,
    cold_idx: Option<usize>,
}

struct ActiveScanHandle {
    ring_id: u64,
    stop_bg: Arc<AtomicBool>,
    scanner_thread: Option<thread::JoinHandle<Option<Value>>>,
    bg_threads: Vec<thread::JoinHandle<(u64, u64)>>,
}

fn build_bench_ring(
    client: &StoreClient,
    seed: u64,
    ring_id: u64,
    ring_size: usize,
    cold_idx: Option<usize>,
) -> BenchRing {
    let runtime = VerifierOwner::client_runtime(client);
    let owner = VerifierOwner::from_client(client);
    let segment = SegmentName::new(format!("bench-seg-{seed:08x}-{ring_id}"));

    let mut keys = Vec::with_capacity(ring_size);
    let mut hot_batch = Vec::with_capacity(4096);
    for idx in 0..ring_size {
        let key_str = format!("h-{seed:016x}-{ring_id}-{idx}");
        let len = expected_slot_length(seed, ring_id, idx);
        let route = make_seeded_route(
            &runtime,
            key_str,
            &segment,
            (idx as u64) * 4096,
            Some((idx as u64) + 1),
            len,
        );
        keys.push(route.key.clone());
        owner.hot_track_route(&route, &runtime);
        if cold_idx != Some(idx) {
            hot_batch.push(route.key);
            if hot_batch.len() == 4096 {
                owner.report_route_hits(&hot_batch);
                hot_batch.clear();
            }
        }
    }
    if !hot_batch.is_empty() {
        owner.report_route_hits(&hot_batch);
    }

    BenchRing {
        owner,
        keys,
        ring_id,
        seed,
        cold_idx,
    }
}

fn reheat_bench_ring(ring: &BenchRing, skip_cold: bool) {
    let mut batch = Vec::with_capacity(4096);
    for (idx, key) in ring.keys.iter().enumerate() {
        if skip_cold && ring.cold_idx == Some(idx) {
            continue;
        }
        batch.push(key.clone());
        if batch.len() == 4096 {
            ring.owner.report_route_hits(&batch);
            batch.clear();
        }
    }
    if !batch.is_empty() {
        ring.owner.report_route_hits(&batch);
    }
}

fn mark_slots_hot(ring: &BenchRing, indices: &[usize]) -> u64 {
    let keys: Vec<ObjectKey> = indices.iter().map(|&i| ring.keys[i].clone()).collect();
    ring.owner.report_route_hits(&keys)
}

fn probe_ring_hit_burst(ring: &BenchRing, probe_seed: u64, burst_len: usize, avoid_cold: bool) -> (u64, u64) {
    let n = ring.keys.len();
    let mut bytes_sum: u64 = 0;
    let mut bytes_xor: u64 = 0;
    for i in 0..burst_len {
        let h = splitmix64(probe_seed ^ (i as u64));
        let mut idx = (h as usize) % n;
        if avoid_cold && ring.cold_idx == Some(idx) {
            idx = (idx + 1) % n;
        }
        let b = ring
            .owner
            .report_route_hits(std::slice::from_ref(&ring.keys[idx]));
        bytes_sum = bytes_sum.wrapping_add(b);
        bytes_xor = bytes_xor.rotate_left(7) ^ b;
    }
    (bytes_sum, bytes_xor)
}

fn start_ring_scan(
    ring: &Arc<BenchRing>,
    num_bg_reporters: usize,
    avoid_cold: bool,
) -> ActiveScanHandle {
    let scanner_barrier = Arc::new(Barrier::new(2));
    let bg_barrier = Arc::new(Barrier::new(num_bg_reporters + 1));
    let stop_bg = Arc::new(AtomicBool::new(false));
    let scan_done = Arc::new(AtomicBool::new(false));

    let scanner_ring = Arc::clone(ring);
    let sb = Arc::clone(&scanner_barrier);
    let scanner_done = Arc::clone(&scan_done);
    let scanner_thread = thread::spawn(move || {
        sb.wait();
        let victim = scanner_ring
            .owner
            .hot_pick_victim(None, VerifierEvictionPolicy::Clock, 0);
        scanner_done.store(true, Ordering::Release);
        victim.as_ref().map(entry_to_json)
    });

    let mut bg_threads = Vec::with_capacity(num_bg_reporters);
    for tid in 0..num_bg_reporters {
        let bg_ring = Arc::clone(ring);
        let bb = Arc::clone(&bg_barrier);
        let bg_stop = Arc::clone(&stop_bg);
        let bg_done = Arc::clone(&scan_done);
        let handle = thread::spawn(move || {
            let n = bg_ring.keys.len();
            let mut state = bg_ring.seed ^ ((tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut hits = 0u64;
            let mut bytes_xor = 0u64;
            bb.wait();
            while !bg_stop.load(Ordering::Acquire) {
                state = splitmix64(state);
                let mut idx = (state as usize) % n;
                if avoid_cold && bg_ring.cold_idx == Some(idx) {
                    idx = (idx + 1) % n;
                }
                let b = bg_ring
                    .owner
                    .report_route_hits(std::slice::from_ref(&bg_ring.keys[idx]));
                hits += 1;
                bytes_xor ^= b.rotate_left((hits & 63) as u32);
                if bg_done.load(Ordering::Acquire) && hits >= 4 {
                    thread::sleep(Duration::from_micros(600));
                } else {
                    thread::sleep(Duration::from_micros(500));
                }
            }
            (hits, bytes_xor)
        });
        bg_threads.push(handle);
    }

    scanner_barrier.wait();
    thread::sleep(Duration::from_millis(2));
    bg_barrier.wait();

    ActiveScanHandle {
        ring_id: ring.ring_id,
        stop_bg,
        scanner_thread: Some(scanner_thread),
        bg_threads,
    }
}

fn finish_ring_scan(mut handle: ActiveScanHandle) -> Value {
    let victim = handle
        .scanner_thread
        .take()
        .expect("scanner thread present")
        .join()
        .expect("scanner thread panicked");
    handle.stop_bg.store(true, Ordering::Release);
    let mut total_bg_hits = 0u64;
    let mut total_bg_xor = 0u64;
    for t in handle.bg_threads {
        let (h, x) = t.join().expect("bg reporter thread panicked");
        total_bg_hits += h;
        total_bg_xor ^= x;
    }
    json!({
        "ring_id": handle.ring_id,
        "victim": victim,
        "bg_hits": total_bg_hits,
        "bg_bytes_xor": total_bg_xor,
    })
}

/// Executes all functional, victim-protection, and concurrency checks and returns
/// RAW observations ONLY (zero in-process pass/fail verdicts). Trusted root parent grades everything.
fn collect_correctness_observations(seed: u64, check_reservation_reheat: bool) -> Value {
    // 1. Empty ring & single-slot lifecycle
    let obs_empty = {
        let rt = ClientRuntimeId::new(format!("empty-{seed:016x}"), ClientEpoch(1));
        let tracker = VerifierTracker::for_runtime(&rt);
        let empty_pick = tracker
            .pick_victim(None, VerifierEvictionPolicy::Clock, 0)
            .map(|v| v.route_key().to_string());
        let seg = SegmentName::new("seg-single");
        let r = make_seeded_route(&rt, format!("only-{seed:016x}"), &seg, 0, Some(1), 1024);
        tracker.track_route(&r, &rt);
        let first_v = tracker.pick_victim(None, VerifierEvictionPolicy::Clock, 0);
        let first_pick = first_v.as_ref().map(|v| v.route_key().to_string());
        let mut after_remove_pick = None;
        if let Some(ref id) = first_v {
            tracker.remove_id(id);
            after_remove_pick = tracker
                .pick_victim(None, VerifierEvictionPolicy::Clock, 0)
                .map(|v| v.route_key().to_string());
        }
        json!({
            "empty_pick": empty_pick,
            "first_pick": first_pick,
            "after_remove_pick": after_remove_pick,
        })
    };

    // 2. Cold-before-hot ordering & fresh-write vs read-hot credit hierarchy
    let obs_order = {
        let rt = ClientRuntimeId::new(format!("order-{seed:016x}"), ClientEpoch(1));
        let tracker = VerifierTracker::for_runtime(&rt);
        let seg = SegmentName::new(format!("seg-order-{seed:08x}"));
        let cold_idx = (splitmix64(seed ^ 0x11) as usize) % 64;
        for i in 0..64usize {
            let k = format!("ord-{seed:016x}-{i}");
            let r = make_seeded_route(&rt, k, &seg, (i as u64) * 512, Some(i as u64 + 1), 512);
            tracker.track_route(&r, &rt);
            if i != cold_idx {
                tracker.mark_hot_keys(std::slice::from_ref(&r.key));
            }
        }
        let picked_cold = tracker
            .pick_victim(None, VerifierEvictionPolicy::Clock, 0)
            .map(|v| v.route_key().to_string());

        let client = make_test_client(&format!("fresh-{seed:016x}"), 4096);
        let owner = VerifierOwner::from_client(&client);
        let ort = VerifierOwner::client_runtime(&client);
        let seg2 = SegmentName::new("seg-credits");
        let len_hot = expected_slot_length(seed, 7, 1);
        let len_fresh = expected_slot_length(seed, 7, 2);
        let r_hot = make_seeded_route(&ort, format!("hot-{seed:016x}"), &seg2, 0, Some(10), len_hot);
        let r_fresh = make_seeded_route(
            &ort,
            format!("fresh-{seed:016x}"),
            &seg2,
            4096,
            Some(11),
            len_fresh,
        );
        owner.track_route(&r_hot);
        owner.track_route(&r_fresh);
        let report_bytes = owner.report_route_hits(std::slice::from_ref(&r_hot.key));
        let v1 = owner.hot_pick_victim(None, VerifierEvictionPolicy::Clock, 0);
        let v1_key = v1.as_ref().map(|v| v.route_key().to_string());
        if let Some(ref id) = v1 {
            owner.hot_remove_id(id);
        }
        let v2_key = owner
            .hot_pick_victim(None, VerifierEvictionPolicy::Clock, 0)
            .map(|v| v.route_key().to_string());

        json!({
            "picked_cold": picked_cold,
            "report_bytes": report_bytes,
            "v1_key": v1_key,
            "v2_key": v2_key,
        })
    };

    // 3. Segment affinity past multiple scan chunks + absent segment + ColdestLargestFirst + slot reuse
    let obs_seg = {
        let rt = ClientRuntimeId::new(format!("segaff-{seed:016x}"), ClientEpoch(1));
        let tracker = VerifierTracker::new_default();
        let seg_other = SegmentName::new(format!("seg-other-{seed:08x}"));
        let seg_target = SegmentName::new(format!("seg-target-{seed:08x}"));
        let seg_absent = SegmentName::new(format!("seg-absent-{seed:08x}"));
        for i in 0..9_000usize {
            let r = make_seeded_route(
                &rt,
                format!("other-{seed:08x}-{i}"),
                &seg_other,
                (i as u64) * 64,
                Some(i as u64 + 1),
                64,
            );
            tracker.track_route(&r, &rt);
        }
        let target_route = make_seeded_route(
            &rt,
            format!("tail-target-{seed:016x}"),
            &seg_target,
            999_999,
            Some(999_999),
            4096,
        );
        tracker.track_route(&target_route, &rt);
        tracker.mark_hot_keys(std::slice::from_ref(&target_route.key));

        let absent_pick = tracker
            .pick_victim(Some(&seg_absent), VerifierEvictionPolicy::Clock, 0)
            .map(|v| v.route_key().to_string());
        let target_pick = tracker
            .pick_victim(Some(&seg_target), VerifierEvictionPolicy::Clock, 0)
            .map(|v| v.route_key().to_string());
        tracker.untrack_route(&target_route, &rt);
        let after_untrack_pick = tracker
            .pick_victim(Some(&seg_target), VerifierEvictionPolicy::Clock, 0)
            .map(|v| v.route_key().to_string());

        let clf = VerifierTracker::for_runtime(&rt);
        let seg_clf = SegmentName::new("seg-clf");
        let small = make_seeded_route(&rt, format!("clf-s-{seed:08x}"), &seg_clf, 0, Some(1), 1024);
        let big_hot = make_seeded_route(
            &rt,
            format!("clf-h-{seed:08x}"),
            &seg_clf,
            1024,
            Some(2),
            65536,
        );
        let med_cold = make_seeded_route(
            &rt,
            format!("clf-m-{seed:08x}"),
            &seg_clf,
            66560,
            Some(3),
            8192,
        );
        clf.track_route(&small, &rt);
        clf.track_route(&big_hot, &rt);
        clf.track_route(&med_cold, &rt);
        clf.mark_hot_keys(std::slice::from_ref(&big_hot.key));
        let clf_pick = clf
            .pick_victim(
                Some(&seg_clf),
                VerifierEvictionPolicy::ColdestLargestFirst,
                3,
            )
            .map(|v| v.route_key().to_string());

        let reuse = VerifierTracker::for_runtime(&rt);
        let seg_reuse = SegmentName::new("seg-reuse");
        for i in 0..32usize {
            let r = make_seeded_route(
                &rt,
                format!("ru-{seed:08x}-{i}"),
                &seg_reuse,
                (i as u64) * 64,
                Some(i as u64 + 1),
                64,
            );
            reuse.track_route(&r, &rt);
            if i % 2 == 0 {
                reuse.untrack_route(&r, &rt);
            }
        }
        for i in 32..48usize {
            let r = make_seeded_route(
                &rt,
                format!("ru-{seed:08x}-{i}"),
                &seg_reuse,
                (i as u64) * 64,
                Some(i as u64 + 1),
                64,
            );
            reuse.track_route(&r, &rt);
        }
        let mut reuse_evicted: Vec<String> = Vec::new();
        for _ in 0..64 {
            let Some(v) = reuse.pick_victim(None, VerifierEvictionPolicy::Clock, 0) else {
                break;
            };
            reuse_evicted.push(v.route_key().to_string());
            reuse.remove_id(&v);
        }

        json!({
            "absent_pick": absent_pick,
            "target_pick": target_pick,
            "after_untrack_pick": after_untrack_pick,
            "clf_pick": clf_pick,
            "reuse_evicted": reuse_evicted,
        })
    };

    // 4. Hard-pin and read-pin victim protection via real StoreClient + StorageOwnerState
    let obs_pin = {
        let client = make_test_client(&format!("pin-{seed:016x}"), 32);
        let owner = VerifierOwner::from_client(&client);
        let pin_policy = ReplicationPolicy::new().storage_policy(ObjectStoragePolicy {
            with_hard_pin: true,
            group_ids: vec![format!("grp-{seed:08x}")],
            data_type: "weight".to_string(),
        });
        let hp_key = format!("hp-{seed:016x}");
        let ep_key = format!("ep-{seed:016x}");
        let hp_route = client
            .put_with_policy(&hp_key, b"0123456789abcdef", &pin_policy)
            .expect("hard-pinned put should succeed");
        let ep_route = client
            .put(&ep_key, b"fedcba9876543210")
            .expect("evictable put should succeed");
        owner.sync_route(&hp_route);
        owner.sync_route(&ep_route);

        let first_evict = owner
            .evict_one_for_reservation_blocking(None)
            .unwrap_or(false);
        let hp_after_first = client
            .query_route(&hp_key)
            .unwrap_or(None)
            .map(|r| r.key.0);
        let ep_after_first = client
            .query_route(&ep_key)
            .unwrap_or(None)
            .map(|r| r.key.0);

        let _second_res = owner
            .evict_one_for_reservation_blocking(None)
            .unwrap_or(false);
        let _second_bg = owner.evict_one_blocking_made_progress(None).unwrap_or(false);
        let hp_after_second = client
            .query_route(&hp_key)
            .unwrap_or(None)
            .map(|r| r.key.0);

        let client2 = make_test_client(&format!("rpin-{seed:016x}"), 16);
        let owner2 = VerifierOwner::from_client(&client2);
        let rp_key = format!("rp-{seed:016x}");
        let rp_route = client2
            .put(&rp_key, b"0123456789abcdef")
            .expect("read-pin test put should succeed");
        owner2.sync_route(&rp_route);
        let rp_rep = &rp_route.replicas[0];
        owner2.pin_read(&rp_rep.segment_name, rp_rep.segment_offset);
        let _pinned_evict = owner2
            .evict_one_for_reservation_blocking(None)
            .unwrap_or(false);
        let rp_while_pinned = client2
            .query_route(&rp_key)
            .unwrap_or(None)
            .map(|r| r.key.0);
        owner2.unpin_read(&rp_rep.segment_name, rp_rep.segment_offset);
        let unpinned_evict = owner2
            .evict_one_for_reservation_blocking(None)
            .unwrap_or(false);
        let rp_after_unpin = client2
            .query_route(&rp_key)
            .unwrap_or(None)
            .map(|r| r.key.0);

        json!({
            "first_evict": first_evict,
            "hp_put_key": hp_route.key.0,
            "hp_after_first": hp_after_first,
            "ep_after_first": ep_after_first,
            "hp_after_second": hp_after_second,
            "rp_put_key": rp_route.key.0,
            "rp_while_pinned": rp_while_pinned,
            "unpinned_evict": unpinned_evict,
            "rp_after_unpin": rp_after_unpin,
        })
    };

    // 5. Live concurrent append preserves initial ring scan extent
    let obs_append = {
        let mut trial_victims: Vec<Option<String>> = Vec::with_capacity(8);
        for trial in 0..8u64 {
            let rt = ClientRuntimeId::new(format!("grow-{seed:016x}-{trial}"), ClientEpoch(1));
            let tracker = Arc::new(VerifierTracker::new_default());
            let seg_other = SegmentName::new(format!("grow-other-{trial}"));
            let seg_target = SegmentName::new(format!("grow-target-{seed:08x}-{trial}"));
            let init_n = 131_072usize;
            for i in 0..init_n {
                let r = make_seeded_route(
                    &rt,
                    format!("gi-{trial}-{i}"),
                    &seg_other,
                    (i as u64) * 64,
                    Some(i as u64 + 1),
                    64,
                );
                tracker.track_route(&r, &rt);
            }
            let target = make_seeded_route(
                &rt,
                format!("gt-{seed:016x}-{trial}"),
                &seg_target,
                (init_n as u64) * 64,
                Some(init_n as u64 + 1),
                64,
            );
            tracker.track_route(&target, &rt);
            tracker.mark_hot_keys(std::slice::from_ref(&target.key));

            let barrier = Arc::new(Barrier::new(3));
            let stop = Arc::new(AtomicBool::new(false));
            let mut writers = Vec::new();
            for w in 0..2u64 {
                let t = Arc::clone(&tracker);
                let b = Arc::clone(&barrier);
                let s = Arc::clone(&stop);
                let rtw = rt.clone();
                let segw = seg_other.clone();
                writers.push(thread::spawn(move || {
                    let routes: Vec<ObjectRoute> = (0..32_768usize)
                        .map(|i| {
                            let idx = (init_n + 100) + (w as usize) * 40_000 + i;
                            make_seeded_route(
                                &rtw,
                                format!("ga-{trial}-{w}-{i}"),
                                &segw,
                                (idx as u64) * 64,
                                Some(idx as u64 + 1),
                                64,
                            )
                        })
                        .collect();
                    b.wait();
                    for r in &routes {
                        if s.load(Ordering::Relaxed) {
                            break;
                        }
                        t.track_route(r, &rtw);
                    }
                }));
            }
            barrier.wait();
            let victim = tracker
                .pick_victim(Some(&seg_target), VerifierEvictionPolicy::Clock, 0)
                .map(|v| v.route_key().to_string());
            stop.store(true, Ordering::Release);
            let mut writer_panicked = false;
            for w in writers {
                if w.join().is_err() {
                    writer_panicked = true;
                }
            }
            if writer_panicked {
                trial_victims.push(Some("__WRITER_PANIC__".to_string()));
            } else {
                trial_victims.push(victim);
            }
        }
        json!({ "trial_victims": trial_victims })
    };

    // 6. Live concurrent shrink (rebuild) + competing pickers + hit reporters race safety
    let obs_shrink = {
        let rt = ClientRuntimeId::new(format!("shrink-{seed:016x}"), ClientEpoch(1));
        let tracker = Arc::new(VerifierTracker::for_runtime(&rt));
        let seg = SegmentName::new(format!("seg-shrink-{seed:08x}"));
        let full_n = 131_072usize;
        let small_n = 24usize;
        let mut valid_keys = HashSet::with_capacity(full_n + 4096);
        let mut full_routes = Vec::with_capacity(full_n);
        for i in 0..full_n {
            let k = format!("sh-{seed:08x}-{i}");
            valid_keys.insert(k.clone());
            full_routes.push(make_seeded_route(
                &rt,
                k,
                &seg,
                (i as u64) * 64,
                Some(i as u64 + 1),
                64,
            ));
        }
        let small_routes = full_routes[..small_n].to_vec();
        let append_routes: Vec<ObjectRoute> = (0..1024usize)
            .map(|i| {
                let k = format!("sha-{seed:08x}-{i}");
                valid_keys.insert(k.clone());
                make_seeded_route(
                    &rt,
                    k,
                    &seg,
                    ((full_n + i) as u64) * 64,
                    Some((full_n + i) as u64 + 1),
                    64,
                )
            })
            .collect();

        let all_keys: Vec<ObjectKey> = full_routes.iter().map(|r| r.key.clone()).collect();
        tracker.rebuild(&full_routes, &rt);
        tracker.mark_hot_keys(&all_keys);

        let stop = Arc::new(AtomicBool::new(false));
        let valid_keys = Arc::new(valid_keys);
        let total_picks = Arc::new(AtomicU64::new(0));
        let mut picker_handles = Vec::new();
        let mut aux_handles = Vec::new();

        for _ in 0..2 {
            let t = Arc::clone(&tracker);
            let s = Arc::clone(&stop);
            let vk = Arc::clone(&valid_keys);
            let tp = Arc::clone(&total_picks);
            picker_handles.push(thread::spawn(move || {
                let mut invalid_keys: Vec<String> = Vec::new();
                let mut sample_keys: Vec<String> = Vec::new();
                while !s.load(Ordering::Acquire) {
                    if let Some(v) = t.pick_victim(None, VerifierEvictionPolicy::Clock, 0) {
                        let rk = v.route_key().to_string();
                        tp.fetch_add(1, Ordering::Relaxed);
                        if !vk.contains(&rk) && invalid_keys.len() < 8 {
                            invalid_keys.push(rk.clone());
                        }
                        if sample_keys.len() < 16 {
                            sample_keys.push(rk);
                        }
                    }
                }
                (invalid_keys, sample_keys)
            }));
        }
        for h in 0..2usize {
            let t = Arc::clone(&tracker);
            let s = Arc::clone(&stop);
            let ks = all_keys.clone();
            aux_handles.push(thread::spawn(move || {
                let mut i = h * 777;
                while !s.load(Ordering::Acquire) {
                    let idx = i % ks.len();
                    t.mark_hot_keys(std::slice::from_ref(&ks[idx]));
                    i = i.wrapping_add(131);
                }
            }));
        }
        {
            let t = Arc::clone(&tracker);
            let s = Arc::clone(&stop);
            let rta = rt.clone();
            let ar = append_routes.clone();
            aux_handles.push(thread::spawn(move || {
                let mut idx = 0usize;
                while !s.load(Ordering::Acquire) {
                    t.track_route(&ar[idx % ar.len()], &rta);
                    idx = idx.wrapping_add(1);
                }
            }));
        }

        for round in 0..18usize {
            if round % 3 == 0 {
                tracker.rebuild(&full_routes, &rt);
                tracker.mark_hot_keys(&all_keys);
                thread::sleep(Duration::from_micros(600));
            } else if round % 3 == 1 {
                tracker.rebuild(&small_routes, &rt);
                thread::sleep(Duration::from_micros(300));
            } else {
                tracker.rebuild(&[], &rt);
                thread::sleep(Duration::from_micros(300));
            }
        }
        stop.store(true, Ordering::Release);

        let mut thread_panicked = false;
        let mut invalid_keys: Vec<String> = Vec::new();
        let mut sample_keys: Vec<String> = Vec::new();
        for ph in picker_handles {
            match ph.join() {
                Ok((inv, samp)) => {
                    invalid_keys.extend(inv);
                    sample_keys.extend(samp);
                }
                Err(_) => {
                    thread_panicked = true;
                }
            }
        }
        for ah in aux_handles {
            if ah.join().is_err() {
                thread_panicked = true;
            }
        }

        let post_victim = if thread_panicked {
            None
        } else {
            tracker.rebuild(&small_routes[..4], &rt);
            tracker
                .pick_victim(None, VerifierEvictionPolicy::Clock, 0)
                .map(|v| v.route_key().to_string())
        };

        json!({
            "thread_panicked": thread_panicked,
            "total_picks": total_picks.load(Ordering::Acquire),
            "invalid_keys": invalid_keys,
            "sample_keys": sample_keys,
            "post_victim": post_victim,
        })
    };

    // 7. Bounded scan termination under continuous reheating & foreground reservation fallback
    let obs_bound = {
        let rt = ClientRuntimeId::new(format!("bound-{seed:016x}"), ClientEpoch(1));
        let tracker = Arc::new(VerifierTracker::new_default());
        let seg_pad = SegmentName::new("seg-bound-pad");
        let seg_hot = SegmentName::new("seg-bound-hot");
        let target = make_seeded_route(
            &rt,
            format!("bh-{seed:016x}"),
            &seg_hot,
            10_000_000,
            Some(9_999_999),
            64,
        );
        tracker.track_route(&target, &rt);
        let bound_pad_n = 262_144usize;
        for i in 0..bound_pad_n {
            let r = make_seeded_route(
                &rt,
                format!("bp-{i}"),
                &seg_pad,
                (i as u64) * 64,
                Some(i as u64 + 1),
                64,
            );
            tracker.track_route(&r, &rt);
        }
        tracker.mark_hot_keys(std::slice::from_ref(&target.key));

        let stop_rh = Arc::new(AtomicBool::new(false));
        let ready_rh = Arc::new(Barrier::new(3));
        let mut rh_threads = Vec::new();
        for _ in 0..2 {
            let rh_tracker = Arc::clone(&tracker);
            let rh_stop = Arc::clone(&stop_rh);
            let rh_ready = Arc::clone(&ready_rh);
            let rh_key = target.key.clone();
            rh_threads.push(thread::spawn(move || {
                rh_ready.wait();
                while !rh_stop.load(Ordering::Acquire) {
                    rh_tracker.mark_hot_keys(std::slice::from_ref(&rh_key));
                }
            }));
        }
        ready_rh.wait();
        thread::sleep(Duration::from_millis(2));

        // Run 10 bounded routine scans with a 5s watchdog so livelocked scans report cleanly.
        let (tx, rx) = mpsc::channel();
        let scan_tracker = Arc::clone(&tracker);
        let scan_key = target.key.clone();
        let scan_seg = seg_hot.clone();
        let _scan_worker = thread::spawn(move || {
            let mut picks: Vec<Option<String>> = Vec::with_capacity(10);
            for _ in 0..10 {
                scan_tracker.mark_hot_keys(std::slice::from_ref(&scan_key));
                let res = scan_tracker
                    .pick_victim(Some(&scan_seg), VerifierEvictionPolicy::Clock, 0)
                    .map(|v| v.route_key().to_string());
                picks.push(res);
            }
            let _ = tx.send(picks);
        });

        let (routine_timed_out, routine_picks) = match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(picks) => (false, picks),
            Err(_) => (true, Vec::new()),
        };
        stop_rh.store(true, Ordering::Release);
        for th in rh_threads {
            let _ = th.join();
        }

        let mut reservation_rounds: Vec<Value> = Vec::new();
        if check_reservation_reheat && !routine_timed_out {
            for round in 0..2u64 {
                let client = make_test_client(&format!("resfb-{seed:016x}-{round}"), 128);
                let mut res_keys = Vec::with_capacity(8);
                let mut res_routes = Vec::with_capacity(8);
                for idx in 0..8usize {
                    let k = format!("rf{round}-{idx}-{seed:016x}");
                    let r = client.put(&k, b"0123456789abcdef").expect("put res key");
                    res_keys.push(k);
                    res_routes.push(r);
                }
                let seg_res = res_routes[0].replicas[0].segment_name.clone();
                let seg_pad2 = SegmentName::new(format!("seg-res-pad-{round}"));
                let owner = VerifierOwner::from_client(&client);
                let ort = VerifierOwner::client_runtime(&client);

                let eighth = 65_536usize;
                owner.hot_rebuild(&[], &ort);
                for e in 0..8usize {
                    owner.hot_track_route(&res_routes[e], &ort);
                    for i in 0..eighth {
                        let g = e * eighth + i;
                        let pr = make_seeded_route(
                            &ort,
                            format!("rp-{round}-{g}"),
                            &seg_pad2,
                            (g as u64) * 64,
                            Some(g as u64 + 1000),
                            64,
                        );
                        owner.hot_track_route(&pr, &ort);
                    }
                }
                let hot_keys: Vec<ObjectKey> = res_routes.iter().map(|r| r.key.clone()).collect();
                owner.report_route_hits(&hot_keys);

                let stop2 = Arc::new(AtomicBool::new(false));
                let ready2 = Arc::new(Barrier::new(2));
                let o2 = owner.clone();
                let s2 = Arc::clone(&stop2);
                let b2 = Arc::clone(&ready2);
                let hk2 = hot_keys.clone();
                let reheater = thread::spawn(move || {
                    b2.wait();
                    while !s2.load(Ordering::Acquire) {
                        o2.report_route_hits(&hk2);
                        let until = Instant::now() + Duration::from_micros(500);
                        while Instant::now() < until {
                            if s2.load(Ordering::Acquire) {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                    }
                });
                ready2.wait();
                thread::sleep(Duration::from_millis(2));

                let mut reclaimed = false;
                for _ in 0..2 {
                    if owner
                        .evict_one_for_reservation_blocking(Some(&seg_res))
                        .unwrap_or(false)
                    {
                        reclaimed = true;
                        break;
                    }
                }
                stop2.store(true, Ordering::Release);
                let _ = reheater.join();

                let surviving_keys: Vec<String> = res_keys
                    .iter()
                    .filter(|k| client.query_route(k).unwrap_or(None).is_some())
                    .cloned()
                    .collect();
                reservation_rounds.push(json!({
                    "reclaimed": reclaimed,
                    "surviving_keys": surviving_keys,
                }));
            }
        }

        json!({
            "routine_timed_out": routine_timed_out,
            "routine_picks": routine_picks,
            "reservation_rounds": reservation_rounds,
        })
    };

    json!({
        "empty_and_single": obs_empty,
        "cold_before_hot_and_credits": obs_order,
        "segment_affinity_clf_reuse": obs_seg,
        "victim_pin_protection": obs_pin,
        "concurrent_append_extent": obs_append,
        "concurrent_shrink_and_pickers": obs_shrink,
        "bounded_reheat_and_reservation": obs_bound,
    })
}

fn send_frame(obs: &mut File, session_nonce: &str, mut val: Value) {
    if let Some(obj) = val.as_object_mut() {
        obj.insert("session_nonce".into(), json!(session_nonce));
    }
    let mut line = serde_json::to_string(&val).expect("serialize frame");
    line.push('\n');
    obs.write_all(line.as_bytes()).expect("write obs pipe");
    obs.flush().expect("flush obs pipe");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cmd_fd: Option<i32> = None;
    let mut obs_fd: Option<i32> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cmd-fd" => {
                cmd_fd = Some(args[i + 1].parse().expect("valid cmd-fd"));
                i += 2;
            }
            "--obs-fd" => {
                obs_fd = Some(args[i + 1].parse().expect("valid obs-fd"));
                i += 2;
            }
            other => panic!("unknown arg: {other}"),
        }
    }

    let cmd_fd = cmd_fd.expect("missing --cmd-fd");
    let obs_fd = obs_fd.expect("missing --obs-fd");

    // Safety: parent passed open inherited O_CLOEXEC pipe descriptors exclusively to this process.
    let cmd_file = unsafe { File::from_raw_fd(cmd_fd) };
    let mut obs_file = unsafe { File::from_raw_fd(obs_fd) };
    let mut reader = BufReader::new(cmd_file);

    // Receive session_nonce exclusively over the private command pipe (never argv/env).
    let mut line = String::new();
    let n = reader.read_line(&mut line).expect("read init frame");
    assert!(n > 0, "unexpected EOF before init");
    let init_req: Value = serde_json::from_str(line.trim()).expect("parse init json");
    assert_eq!(init_req.get("op").and_then(Value::as_str), Some("init"));
    let session_nonce = init_req["session_nonce"]
        .as_str()
        .expect("init session_nonce")
        .to_string();
    let init_nonce = init_req["nonce"].as_str().expect("init nonce").to_string();
    send_frame(
        &mut obs_file,
        &session_nonce,
        json!({"event": "ready", "nonce": init_nonce}),
    );

    let mut bench_ring: Option<Arc<BenchRing>> = None;
    let mut bench_client: Option<StoreClient> = None;
    let mut active_scan: Option<ActiveScanHandle> = None;
    let mut cold_bench: Option<ColdBenchState> = None;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read cmd pipe");
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = serde_json::from_str(trimmed).expect("parse cmd json");
        let op = req.get("op").and_then(Value::as_str).expect("missing op");
        let cmd_nonce = req
            .get("nonce")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        match op {
            "correctness_suite" => {
                let seed = req["seed"].as_u64().expect("seed u64");
                let check_res = req
                    .get("check_reservation_reheat")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let observations = collect_correctness_observations(seed, check_res);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "correctness_done",
                        "nonce": cmd_nonce,
                        "observations": observations,
                    }),
                );
            }
            "cold_setup" => {
                let seed = req["seed"].as_u64().expect("seed u64");
                let ring_size = req["ring_size"].as_u64().expect("ring_size") as usize;
                cold_bench = Some(build_cold_bench(seed, ring_size));
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "cold_setup_done",
                        "nonce": cmd_nonce,
                    }),
                );
            }
            "cold_run" => {
                let picks = req["picks"].as_u64().expect("picks") as usize;
                let state = cold_bench.as_ref().expect("cold_setup must precede cold_run");
                let result = run_cold_bench_picks(state, picks, &cmd_nonce);
                cold_bench = None;
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "cold_run_done",
                        "nonce": cmd_nonce,
                        "result": result,
                    }),
                );
            }
            "bench_setup" => {
                let seed = req["seed"].as_u64().expect("seed u64");
                let ring_size = req["ring_size"].as_u64().expect("ring_size") as usize;
                let cold_idx = req.get("cold_idx").and_then(Value::as_u64).map(|v| v as usize);
                if let Some(prev) = active_scan.take() {
                    let _ = finish_ring_scan(prev);
                }
                bench_ring = None;
                bench_client = None;

                let client = make_test_client(&format!("bench-{seed:08x}"), 4096);
                let ring = build_bench_ring(&client, seed, 0, ring_size, cold_idx);
                bench_ring = Some(Arc::new(ring));
                bench_client = Some(client);

                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "bench_setup_done",
                        "nonce": cmd_nonce,
                        "cold_idx": cold_idx,
                    }),
                );
            }
            "mark_slots_hot" => {
                let indices: Vec<usize> = req["indices"]
                    .as_array()
                    .expect("indices array")
                    .iter()
                    .map(|v| v.as_u64().expect("idx u64") as usize)
                    .collect();
                let ring = bench_ring.as_ref().expect("bench_ring initialized");
                let bytes = mark_slots_hot(ring, &indices);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "mark_slots_hot_done",
                        "nonce": cmd_nonce,
                        "bytes": bytes,
                    }),
                );
            }
            "reheat_ring" => {
                let skip_cold = req
                    .get("skip_cold")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let ring = bench_ring.as_ref().expect("bench_ring initialized");
                reheat_bench_ring(ring, skip_cold);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "reheat_done",
                        "nonce": cmd_nonce,
                    }),
                );
            }
            "start_ring_scan" => {
                let num_bg = req["num_bg_reporters"].as_u64().expect("num_bg_reporters") as usize;
                let avoid_cold = req
                    .get("avoid_cold")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                assert!(active_scan.is_none(), "scan already active");
                let ring = bench_ring.as_ref().expect("bench_ring initialized");
                let handle = start_ring_scan(ring, num_bg, avoid_cold);
                active_scan = Some(handle);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "ring_scan_started",
                        "nonce": cmd_nonce,
                    }),
                );
            }
            "probe_hit_burst" => {
                let probe_seed = req["probe_seed"].as_u64().expect("probe_seed u64");
                let burst_len = req["burst_len"].as_u64().expect("burst_len u64") as usize;
                let avoid_cold = req
                    .get("avoid_cold")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let ring = bench_ring.as_ref().expect("bench_ring initialized");
                let (bytes_sum, bytes_xor) =
                    probe_ring_hit_burst(ring, probe_seed, burst_len, avoid_cold);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "hit_burst_ack",
                        "nonce": cmd_nonce,
                        "bytes_sum": bytes_sum,
                        "bytes_xor": bytes_xor,
                    }),
                );
            }
            "join_ring_scan" => {
                let handle = active_scan.take().expect("no active scan");
                let summary = finish_ring_scan(handle);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "ring_scan_done",
                        "nonce": cmd_nonce,
                        "summary": summary,
                    }),
                );
            }
            "verify_cooled_ring" => {
                let protect_indices: Vec<usize> = req["protect_indices"]
                    .as_array()
                    .expect("protect_indices array")
                    .iter()
                    .map(|v| v.as_u64().expect("idx u64") as usize)
                    .collect();
                let ring = bench_ring.as_ref().expect("bench_ring initialized");
                let bytes = mark_slots_hot(ring, &protect_indices);
                let victim = ring
                    .owner
                    .hot_pick_victim(None, VerifierEvictionPolicy::Clock, 0)
                    .as_ref()
                    .map(entry_to_json);
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "verify_cooled_done",
                        "nonce": cmd_nonce,
                        "bytes": bytes,
                        "victim": victim,
                    }),
                );
            }
            "teardown_bench" => {
                if let Some(prev) = active_scan.take() {
                    let _ = finish_ring_scan(prev);
                }
                bench_ring = None;
                bench_client = None;
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({
                        "event": "teardown_done",
                        "nonce": cmd_nonce,
                    }),
                );
            }
            "shutdown" => {
                if let Some(prev) = active_scan.take() {
                    let _ = finish_ring_scan(prev);
                }
                send_frame(
                    &mut obs_file,
                    &session_nonce,
                    json!({"event": "bye", "nonce": cmd_nonce}),
                );
                break;
            }
            other => panic!("unsupported op: {other}"),
        }
    }
}
