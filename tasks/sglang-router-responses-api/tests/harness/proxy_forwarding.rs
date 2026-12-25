// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The router's Base `tests/proxy/header_forwarding.rs` and `tests/proxy/failover.rs`, run against
//! the router process. The header test sends its request over a raw socket with a chunked body,
//! so it can carry the hop-by-hop and client-side headers the router must not pass on. A real
//! request cannot carry a false `Content-Length`, so Base's check that an inbound one is not
//! forwarded becomes a check that the forwarded one matches the forwarded body.

use serde_json::json;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::common::mock_worker::MockWorker;
use crate::common::router::Router;

#[tokio::test]
async fn forwards_whitelisted_headers_strips_others() {
    let worker = MockWorker::start(vec![]).await;
    let router = Router::start(&[&worker.url], &[]).await;

    let body = serde_json::to_vec(&json!({
        "model":"tiny","messages":[{"role":"user","content":"hi"}]
    }))
    .unwrap();
    let mut request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         host: example.com\r\n\
         content-type: application/json\r\n\
         authorization: Bearer test\r\n\
         x-request-id: abc-123\r\n\
         x-sgl-route-key: k1\r\n\
         cookie: should-not-forward=true\r\n\
         transfer-encoding: chunked\r\n\
         connection: close\r\n\
         \r\n\
         {:x}\r\n",
        body.len()
    )
    .into_bytes();
    request.extend_from_slice(&body);
    request.extend_from_slice(b"\r\n0\r\n\r\n");
    let mut sock = TcpStream::connect(router.url.trim_start_matches("http://"))
        .await
        .unwrap();
    sock.write_all(&request).await.unwrap();
    let mut reply = Vec::new();
    tokio::time::timeout(Duration::from_secs(60), sock.read_to_end(&mut reply))
        .await
        .expect("the router did not answer")
        .unwrap();
    assert!(
        reply.starts_with(b"HTTP/1.1 200 "),
        "{}",
        String::from_utf8_lossy(&reply)
    );

    let seen = worker.captured.lock().unwrap();
    // Whitelisted headers are forwarded with their inbound VALUES intact —
    // a regression that mangles, uppercases, or drops the value (e.g.,
    // forwarding the name but not the value) must fail this assertion.
    assert_eq!(
        seen.headers.get("authorization").map(String::as_str),
        Some("Bearer test"),
        "authorization must be forwarded with its inbound value verbatim",
    );
    assert_eq!(
        seen.headers.get("x-request-id").map(String::as_str),
        Some("abc-123"),
        "x-request-id must be forwarded with its inbound value verbatim",
    );
    assert_eq!(
        seen.headers.get("x-sgl-route-key").map(String::as_str),
        Some("k1"),
        "x-sgl-route-key must be forwarded with its inbound value verbatim",
    );
    // Cookie must be stripped.
    assert!(!seen.seen.contains("cookie"));
    // transfer-encoding is hop-by-hop and must not be forwarded.
    assert!(
        !seen.seen.contains("transfer-encoding"),
        "transfer-encoding is hop-by-hop and must be stripped"
    );
    let forwarded_len = seen.last_body.as_ref().unwrap().len().to_string();
    assert_eq!(
        seen.headers.get("content-length"),
        Some(&forwarded_len),
        "the forwarded content-length must be that of the forwarded body"
    );
    // Host: the inbound value must not reach the upstream.
    assert_ne!(
        seen.headers.get("host"),
        Some(&"example.com".to_string()),
        "router must not forward the inbound Host header to upstream"
    );
}

#[tokio::test]
async fn failover_when_one_worker_dies() {
    // We expect exactly 1 error — the first call routed to w2 fails and opens
    // its breaker; subsequent round-robin picks rotate among the 2 healthy
    // workers.
    assert_eq!(errors_with_one_dead_worker(1).await, 1);
}

#[tokio::test]
async fn retry_hides_the_dead_worker_entirely() {
    // The request that hits w2 is retried on a live worker instead.
    assert_eq!(errors_with_one_dead_worker(3).await, 0);
}

/// Client-visible errors across 6 round-robin requests over 3 workers, one of them dead.
async fn errors_with_one_dead_worker(max_attempts: u32) -> usize {
    let w1 = MockWorker::start(vec![]).await;
    let w2 = MockWorker::start(vec![]).await;
    let w3 = MockWorker::start(vec![]).await;
    let attempts = max_attempts.to_string();
    // The breaker opens after the first failure.
    let router = Router::start(
        &[&w1.url, &w2.url, &w3.url],
        &[
            "--policy",
            "round_robin",
            "--cb-threshold",
            "1",
            "--cb-cool-down-secs",
            "30",
            "--retry-max-attempts",
            &attempts,
        ],
    )
    .await;
    // w2 stops only after the router registered it, and refuses connections from here on.
    w2.stop().await;

    let mut errs = 0usize;
    for i in 0..6 {
        let body = json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": format!("hi {i}")}],
        });
        let (status, _, _) = router
            .send("POST", "/v1/chat/completions", Some(body), &[])
            .await;
        if !status.is_success() {
            errs += 1;
        }
    }
    errs
}
