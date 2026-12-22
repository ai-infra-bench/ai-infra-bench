use std::collections::BTreeSet;
use std::process::Command;
use std::time::Instant;

use mooncake_store_authority::{LocalRouteTable, ReadableOwners};
use mooncake_store_core::{
    route_reuse_identity, AllocationRouteIdentity, AllocationRouteReferenceState, ClientEpoch,
    ClientRuntimeId, CompatibilityDescriptor, ObjectKey, ObjectRoute, ReplicaRoute, ReplicaTier,
    RouteState, RouteVersion, SegmentName,
};

const WARMUP_KEYS: usize = 4_000;
const TOTAL_KEYS: usize = 54_000;
const MEASURED_KEYS: usize = TOTAL_KEYS - WARMUP_KEYS; // 50,000
const NUM_OWNERS: usize = 32;
const MAX_RSS_BYTES_PER_KEY_1R: f64 = 1_250.0;
const MAX_RSS_BYTES_PER_KEY_3R: f64 = 1_800.0;
const MAX_SCAN_SECONDS: f64 = 10.0;

fn nonce() -> String {
    std::env::var("VERIFIER_NONCE").expect("VERIFIER_NONCE must be set")
}

fn emit_pass(case_name: &str) {
    println!("VERIFIER_PASS:{}:{case_name}", nonce());
}

fn emit_metric(json: &str) {
    println!("VERIFIER_METRIC:{}:{json}", nonce());
}

#[cfg(target_os = "linux")]
fn process_rss_bytes() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: usize = rest
                .split_whitespace()
                .next()
                .expect("VmRSS value")
                .parse()
                .expect("VmRSS integer");
            return kb * 1024;
        }
    }
    panic!("VmRSS not found in /proc/self/status");
}

#[cfg(not(target_os = "linux"))]
fn process_rss_bytes() -> usize {
    let pid = std::process::id().to_string();
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .expect("run ps");
    let kb: usize = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .expect("parse ps rss");
    kb * 1024
}

fn tenant_prefix() -> String {
    let tag = &nonce()[..8.min(nonce().len())];
    format!("t{tag}")
}

fn make_common_route(key: &ObjectKey, idx: usize, replicas_per_key: usize) -> ObjectRoute {
    let mut replicas = Vec::with_capacity(replicas_per_key);
    for r in 0..replicas_per_key {
        let owner_idx = (idx + r * 7) % NUM_OWNERS;
        replicas.push(ReplicaRoute {
            owner: ClientRuntimeId::new(format!("node-{owner_idx:02}"), ClientEpoch((owner_idx % 3 + 1) as u64)),
            segment_name: SegmentName::new(format!("seg-{owner_idx:02}")),
            allocation_id: Some(((idx as u64) * 4 + r as u64) + 1),
            offset: Some(((idx as u64) * 4 + r as u64) * 4096),
            segment_offset: ((idx as u64) * 4 + r as u64) * 4096,
            length: 4096,
            checksum: Some(0xabc0_0000_0000_0000u64 ^ ((idx as u64) << 4) ^ (r as u64)),
            tier: ReplicaTier::Dram,
            priority: r as u16,
        });
    }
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
        replicas,
        cold_backing: None,
        nof_backing: None,
    }
}

fn run_measurement(replicas_per_key: usize, max_rss_per_key: f64, case_name: &str) {
    let tenant = tenant_prefix();
    let keys: Vec<ObjectKey> = (0..TOTAL_KEYS)
        .map(|i| ObjectKey::new(format!("{tenant}::{i:032}")))
        .collect();
    let mut table = LocalRouteTable::default();

    for (i, key) in keys.iter().enumerate().take(WARMUP_KEYS) {
        let route = make_common_route(key, i, replicas_per_key);
        table.replace(key, Some(&route));
    }

    // Measure process RSS strictly across the 50,000-entry growth window.
    let rss_before = process_rss_bytes();
    let t_put = Instant::now();
    for (i, key) in keys.iter().enumerate().skip(WARMUP_KEYS) {
        let route = make_common_route(key, i, replicas_per_key);
        table.replace(key, Some(&route));
    }
    let put_secs = t_put.elapsed().as_secs_f64();
    let rss_after = process_rss_bytes();

    let delta_bytes = rss_after.saturating_sub(rss_before);
    let rss_per_key = delta_bytes as f64 / MEASURED_KEYS as f64;

    // Anti-cheat integrity verification AFTER measuring RSS: ensure every route,
    // reverse index, gauge, and readable lookup is genuinely resident and exact.
    let gauge = table.gauge_snapshot();
    assert_eq!(
        gauge.objects_by_tenant.get(&tenant).copied(),
        Some(TOTAL_KEYS as u64),
        "all {TOTAL_KEYS} routes must be accounted in gauge snapshot"
    );
    let total_replicas: u64 = gauge
        .replicas_by_runtime
        .values()
        .flat_map(|m| m.values())
        .sum();
    assert_eq!(
        total_replicas,
        (TOTAL_KEYS * replicas_per_key) as u64,
        "all replicas must be accounted in gauge snapshot"
    );

    // Sample exact route reconstruction across the entire range.
    let step = 509;
    for idx in (0..TOTAL_KEYS).step_by(step) {
        let expected = make_common_route(&keys[idx], idx, replicas_per_key);
        let actual = table.get(&keys[idx]).expect("sampled route must exist");
        assert_eq!(actual, expected, "route mismatch at index {idx}");

        let rep = &expected.replicas[0];
        let alloc_id = AllocationRouteIdentity {
            owner: rep.owner.clone(),
            segment_name: rep.segment_name.clone(),
            offset_bytes: rep.segment_offset,
            length_bytes: rep.length,
            allocation_id: rep.allocation_id.unwrap(),
        };
        let refs = table.allocation_route_reference_keys(&[alloc_id]).unwrap();
        assert_eq!(refs[0].state, AllocationRouteReferenceState::Exact);
        assert_eq!(refs[0].route_key.as_ref(), Some(&keys[idx]));

        let reuse = route_reuse_identity(&expected).unwrap();
        let reuse_hits = table.list_reuse_candidates(&reuse);
        assert_eq!(reuse_hits.len(), 1);
        assert_eq!(reuse_hits[0].key, keys[idx]);
    }

    // Verify full 54k-key readability sweep speed with populated ReadableOwners.
    let readable = ReadableOwners::from_runtimes(
        (0..NUM_OWNERS)
            .map(|o| ClientRuntimeId::new(format!("node-{o:02}"), ClientEpoch((o % 3 + 1) as u64)))
            .collect::<BTreeSet<_>>(),
    );
    let t_scan = Instant::now();
    let readable_flags = table.contains_and_evict_unreadable(&keys, &readable);
    let scan_secs = t_scan.elapsed().as_secs_f64();
    assert!(
        readable_flags.iter().all(|&ok| ok),
        "all {TOTAL_KEYS} routes must report readable"
    );

    // Verify delete path updates gauges and removes entries cleanly.
    let delete_count = 5_000;
    for key in &keys[TOTAL_KEYS - delete_count..] {
        table.replace(key, None);
    }
    assert_eq!(
        table.gauge_snapshot().objects_by_tenant.get(&tenant).copied(),
        Some((TOTAL_KEYS - delete_count) as u64)
    );
    assert!(table.get(&keys[TOTAL_KEYS - 1]).is_none());

    emit_metric(&format!(
        "{{\"replicas\":{replicas_per_key},\"measured_keys\":{MEASURED_KEYS},\"rss_delta_bytes\":{delta_bytes},\"rss_bytes_per_key\":{rss_per_key:.2},\"max_rss_bytes_per_key\":{max_rss_per_key:.2},\"put_50k_secs\":{put_secs:.3},\"scan_54k_secs\":{scan_secs:.3}}}"
    ));

    assert!(
        rss_per_key <= max_rss_per_key,
        "RSS/key for {replicas_per_key} replica(s) too high: {rss_per_key:.1} B/key > {max_rss_per_key:.1} B/key (delta={delta_bytes} B over {MEASURED_KEYS} keys)"
    );
    assert!(
        scan_secs <= MAX_SCAN_SECONDS,
        "54k readability scan too slow: {scan_secs:.3}s > {MAX_SCAN_SECONDS:.1}s"
    );
    emit_pass(case_name);
}

fn spawn_isolated(subtest_name: &str) {
    let exe = std::env::current_exe().expect("current_exe");
    let status = Command::new(exe)
        .args(["--exact", subtest_name, "--nocapture"])
        .env("SCALE_SUBPROCESS", "1")
        .status()
        .expect("spawn isolated scale subprocess");
    assert!(status.success(), "isolated subprocess {subtest_name} failed: {status}");
}

#[test]
fn case_resident_rss_1_replica_50k() {
    if std::env::var("SCALE_SUBPROCESS").ok().as_deref() == Some("1") {
        run_measurement(1, MAX_RSS_BYTES_PER_KEY_1R, "scale::case_resident_rss_1_replica_50k");
    } else {
        spawn_isolated("case_resident_rss_1_replica_50k");
    }
}

#[test]
fn case_resident_rss_3_replicas_50k() {
    if std::env::var("SCALE_SUBPROCESS").ok().as_deref() == Some("1") {
        run_measurement(3, MAX_RSS_BYTES_PER_KEY_3R, "scale::case_resident_rss_3_replicas_50k");
    } else {
        spawn_isolated("case_resident_rss_3_replicas_50k");
    }
}
