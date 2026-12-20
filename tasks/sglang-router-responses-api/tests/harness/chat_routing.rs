// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Passthrough tests from the router's Base `tests/proxy/chat_routing.rs`, run against the router
//! process: `/v1/responses` dispatches through the chat route, which must keep working unchanged.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::mock_worker::MockWorker;
use crate::common::router::{Reply, Router};

async fn chat(worker: &MockWorker, body: Vec<u8>) -> Reply {
    Router::start(&[&worker.url], &[])
        .await
        .request(
            "POST",
            "/v1/chat/completions",
            Some(body),
            &[("content-type", "application/json")],
        )
        .await
}

fn chat_body(stream: Option<bool>) -> Vec<u8> {
    let mut body = json!({"model": "tiny", "messages": [{"role": "user", "content": "hi"}]});
    if let Some(stream) = stream {
        body["stream"] = json!(stream);
    }
    serde_json::to_vec(&body).unwrap()
}

/// The parsed `data:` payloads of an SSE body, as Base's `common::streaming::parse_sse_data`.
fn parse_sse_data(raw: &[u8]) -> Vec<String> {
    let s = std::str::from_utf8(raw).unwrap_or("");
    s.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|l| l.to_string())
        .collect()
}

#[tokio::test]
async fn non_streaming_returns_200() {
    let worker = MockWorker::start(vec![]).await;
    let res = chat(&worker, chat_body(Some(false))).await;
    assert_eq!(res.status, StatusCode::OK);
    let v: Value = serde_json::from_slice(&res.body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "ok");
}

#[tokio::test]
async fn streaming_chunks_pass_through() {
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker = MockWorker::start(chunks.clone()).await;
    let res = chat(&worker, chat_body(Some(true))).await;
    assert_eq!(res.status, StatusCode::OK);
    assert_eq!(res.content_type(), "text/event-stream; charset=utf-8");

    let data = parse_sse_data(&res.body);
    assert_eq!(data.len(), 3);
    assert!(data[0].contains("\"Hel\""));
    assert!(data[1].contains("\"lo\""));
    assert_eq!(data[2], "[DONE]");
}

#[tokio::test]
async fn non_streaming_upstream_429_preserved() {
    // Regression: a legitimate worker 4xx (rate limit, invalid model, etc.)
    // must be proxied verbatim. The router is only a 502-wrapper for
    // transport failures (connect/dns/timeout); upstream-application errors
    // are OpenAI-compatible passthrough.
    let upstream_body = json!({
        "error": {
            "type": "rate_limit_error",
            "message": "Too many requests",
            "code": "rate_limit_exceeded"
        }
    });
    let worker =
        MockWorker::start_returning_error(StatusCode::TOO_MANY_REQUESTS, upstream_body.clone())
            .await;
    let res = chat(&worker, chat_body(None)).await;
    assert_eq!(
        res.status,
        StatusCode::TOO_MANY_REQUESTS,
        "non-streaming upstream 4xx must be proxied verbatim",
    );
    assert_eq!(res.content_type(), "application/json");
    // Router envelope headers must NOT be set — this is upstream's response.
    assert!(
        res.headers.get("x-router-error-code").is_none(),
        "router envelope header must NOT be set on upstream-passthrough responses",
    );
    assert!(
        res.headers.get("x-router-upstream-status").is_none(),
        "no status was synthesized over the worker, so no x-router-upstream-status",
    );
    let got: Value = serde_json::from_slice(&res.body).unwrap();
    assert_eq!(got, upstream_body, "body bytes must round-trip unchanged");
}

#[tokio::test]
async fn non_streaming_upstream_500_preserved() {
    // Regression: worker-side 5xx (model crashed, OOM, etc.) is proxied
    // verbatim on non-streaming requests. Only transport failures get
    // 502-wrapped.
    let upstream_body = json!({
        "error": {"type": "server_error", "message": "internal worker failure"}
    });
    let worker =
        MockWorker::start_returning_error(StatusCode::INTERNAL_SERVER_ERROR, upstream_body.clone())
            .await;
    let res = chat(&worker, chat_body(None)).await;
    assert_eq!(res.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        res.headers.get("x-router-error-code").is_none(),
        "router envelope must NOT wrap upstream 5xx — passthrough",
    );
    assert!(
        res.headers.get("x-router-upstream-status").is_none(),
        "a complete worker 500 is forwarded verbatim",
    );
    let got: Value = serde_json::from_slice(&res.body).unwrap();
    assert_eq!(got, upstream_body);
}

#[tokio::test]
async fn non_streaming_upstream_4xx_body_passthrough() {
    // Regression: the worker's response bytes must reach the client
    // unmodified — no router envelope wrap, no field rewriting.
    let upstream_body = json!({
        "error": {"type": "invalid_request_error", "message": "bad input"}
    });
    let worker =
        MockWorker::start_returning_error(StatusCode::BAD_REQUEST, upstream_body.clone()).await;
    let res = chat(&worker, chat_body(None)).await;
    assert_eq!(res.status, StatusCode::BAD_REQUEST);
    let got: Value = serde_json::from_slice(&res.body).unwrap();
    assert_eq!(got, upstream_body);
}

#[tokio::test]
async fn malformed_json_returns_400_bad_request() {
    let worker = MockWorker::start(vec![]).await;
    let res = chat(&worker, b"{not json}".to_vec()).await;
    assert_eq!(res.status, StatusCode::BAD_REQUEST);
    assert_eq!(res.headers.get("x-router-error-code").unwrap(), "bad_request");
    // Worker must NOT have received a body for this request.
    let captured = worker.captured.lock().unwrap();
    assert!(
        captured.last_body.is_none(),
        "router must not forward malformed JSON to upstream worker; got body: {:?}",
        captured.last_body
    );
}
