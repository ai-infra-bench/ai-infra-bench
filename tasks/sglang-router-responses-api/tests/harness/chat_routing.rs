// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Passthrough tests from the router's Base `tests/proxy/chat_routing.rs`, run against the router
//! process: `/v1/responses` dispatches through the chat route, which must keep working unchanged.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::mock_worker::MockWorker;
use crate::common::router::{Reply, Router};
use crate::common::streaming::parse_sse_data;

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

/// Base binds a port and drops it; here the worker stops after it registered, so the dispatch
/// to it is refused the same way.
#[tokio::test]
async fn non_streaming_upstream_unreachable_returns_502_unreachable() {
    let worker = MockWorker::start(vec![]).await;
    let dead_url = worker.url.clone();
    let router = Router::start(&[&dead_url], &[]).await;
    worker.stop().await;
    let res = router
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body(None)),
            &[("content-type", "application/json")],
        )
        .await;
    assert_eq!(res.status, StatusCode::BAD_GATEWAY);
    assert_eq!(
        res.headers.get("x-router-error-code").unwrap(),
        "upstream_unreachable"
    );
    let body_str = String::from_utf8_lossy(&res.body);
    assert!(
        body_str.contains("\"code\":\"upstream_unreachable\""),
        "body: {body_str}"
    );
    // Generic message — must not leak reqwest source or worker URL.
    assert!(
        !body_str.contains(&dead_url),
        "worker URL must not leak in client-visible body: {body_str}"
    );
}

#[tokio::test]
async fn streaming_upstream_5xx_preserves_content_type() {
    let worker = MockWorker::start_returning_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        json!({"error": {"type": "upstream", "message": "boom"}}),
    )
    .await;
    let res = chat(&worker, chat_body(Some(true))).await;
    assert_eq!(res.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        res.content_type(),
        "application/json",
        "router must preserve upstream content-type on error, not force text/event-stream"
    );
}

/// The worker reports a model the router was not started for, so the router never reports ready
/// and waits only for the worker to register.
#[tokio::test]
async fn worker_of_another_model_gets_no_traffic() {
    let worker = MockWorker::start(vec![]).await;
    worker.set_server_info(json!({"served_model_name": "ghost-7b"}));
    let router = Router::start_unready(&[&worker.url], &[]).await;
    let body = json!({"model": "ghost-7b", "messages": [{"role": "user", "content": "hi"}]});
    let res = router
        .request(
            "POST",
            "/v1/chat/completions",
            Some(serde_json::to_vec(&body).unwrap()),
            &[("content-type", "application/json")],
        )
        .await;
    assert_eq!(res.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        res.headers.get("x-router-error-code").unwrap(),
        "no_healthy_workers",
    );
    assert!(worker.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn model_alias_routes_as_the_configured_model() {
    const ALIAS: &str = "/weights-repo/snapshots/d89b007b";
    let worker = MockWorker::start(vec![]).await;
    let router = Router::start(
        &[&worker.url],
        &[
            "--model-alias",
            ALIAS,
            "--model-alias",
            "s3://bucket/model",
            "--model-alias",
            "s3://bucket/model:version",
        ],
    )
    .await;
    for (model, forwarded_model) in [
        (ALIAS, "tiny"),
        // SGLang's `base:adapter` LoRA syntax on an alias.
        ("/weights-repo/snapshots/d89b007b:my-lora", "tiny:my-lora"),
        ("s3://bucket/model", "tiny"),
        ("s3://bucket/model:my-lora", "tiny:my-lora"),
        ("s3://bucket/model:version", "tiny"),
        ("s3://bucket/model:version:my-lora", "tiny:my-lora"),
        ("tiny", "tiny"),
        ("tiny:my-lora", "tiny:my-lora"),
        ("dummy", "dummy"),
        (
            "/weights-repo/snapshots/other",
            "/weights-repo/snapshots/other",
        ),
        ("s3://bucket/other:my-lora", "s3://bucket/other:my-lora"),
    ] {
        for (path, mut body) in [
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/completions", json!({"prompt": "hi"})),
            ("/v1/embeddings", json!({"input": "hi"})),
            ("/v1/classify", json!({"input": "hi"})),
        ] {
            body["model"] = model.into();
            let (status, _, _) = router.send("POST", path, Some(body), &[]).await;
            assert_eq!(status, StatusCode::OK, "{path}: model {model}");
            let sent = worker.captured_json().await;
            assert_eq!(sent["model"], forwarded_model, "{path}: model {model}");
            assert_eq!(sent["lora_path"], Value::Null);
        }
    }
}
