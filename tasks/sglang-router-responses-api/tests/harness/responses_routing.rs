// Hidden routing tests for POST /v1/responses: a Responses request is routed like
// /v1/chat/completions (retries on another worker, PD dispatch with bootstrap fields).
// The setup follows the router's own retry.rs and pd_bootstrap_injection.rs tests; the router
// runs as its own process and learns each worker's PD role from the worker's /server_info.

use crate::common::mock_worker::MockWorker;
use crate::common::router::Router;
use axum::http::StatusCode;
use bytes::Bytes;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// A router over `workers`, with legacy round-robin or reorg power-of-two routing.
async fn router_ctx(workers: &[&str], max_attempts: u32, reorg: bool) -> Router {
    let max_attempts = max_attempts.to_string();
    let mut flags = vec!["--retry-max-attempts", max_attempts.as_str()];
    if reorg {
        flags.extend(["--chat-routing", "reorg"]);
    }
    Router::start(workers, &flags).await
}

async fn responses_request(router: &Router, stream: bool) -> (StatusCode, Vec<u8>) {
    let body = json!({"model": "tiny", "input": "hi", "stream": stream});
    let (status, _, body) = router.send("POST", "/v1/responses", Some(body), &[]).await;
    (status, body)
}

fn chat_reply() -> Value {
    json!({"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "tiny",
           "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop"}],
           "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}})
}

const CHAT_STREAM: [&str; 3] = [
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hel\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
];

/// A worker that answers the chat route with a reply the router can convert.
async fn ok_worker(stream: bool) -> MockWorker {
    if stream {
        MockWorker::start(CHAT_STREAM.to_vec()).await
    } else {
        MockWorker::start_returning_error(StatusCode::OK, chat_reply()).await
    }
}

/// Checks that a Responses reply completed, buffered or streamed.
fn assert_completed(response: (StatusCode, Vec<u8>), stream: bool, label: &str) {
    let (status, body) = response;
    assert_eq!(status, StatusCode::OK, "{label}");
    let text = String::from_utf8_lossy(&body).into_owned();
    if stream {
        assert!(text.contains("response.completed"), "{label}: {text}");
    } else {
        let r: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        assert_eq!(r["status"], "completed", "{label}: {text}");
    }
}

fn hit(worker: &MockWorker) -> bool {
    worker.captured.lock().unwrap().last_body.is_some()
}

async fn retries(ctx: &Router) -> u64 {
    let metrics = ctx.metrics().await;
    metrics
        .lines()
        .find_map(|line| line.strip_prefix(r#"sgl_router_retries_total{model_id="tiny"} "#))
        .map_or(0, |count| count.parse().unwrap())
}

/// Requests until the failing workers have been picked; every one still completes.
#[tokio::test]
async fn responses_are_retried_on_another_worker() {
    for reorg in [false, true] {
        for stream in [false, true] {
            let ok = ok_worker(stream).await;
            let unavailable = MockWorker::start_returning_error(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": "rejected"}),
            )
            .await;
            let dead = MockWorker::start(vec![]).await;
            let ctx = router_ctx(&[&ok.url, &unavailable.url, &dead.url], 3, reorg).await;
            // Registered, then gone: a dispatch to it fails to connect.
            dead.stop().await;
            let label = format!("reorg={reorg} stream={stream}");
            for _ in 0..50 {
                let response = responses_request(&ctx, stream).await;
                assert_completed(response, stream, &label);
                if hit(&unavailable) && retries(&ctx).await >= 2 {
                    break;
                }
            }
            assert!(hit(&unavailable), "{label}: 503 worker never picked");
            let count = retries(&ctx).await;
            assert!(count >= 2, "{label}: retries {count}");
        }
    }
}

async fn await_captured_body(mock: &MockWorker, timeout: Duration, label: &str) -> Bytes {
    let start = Instant::now();
    loop {
        let captured = mock.captured.lock().unwrap().last_body.clone();
        if let Some(b) = captured {
            return b;
        }
        if start.elapsed() > timeout {
            panic!("{label}: no request body captured within {timeout:?}");
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// In PD mode a Responses request reaches both the prefill and the decode worker, with the
/// prefill's bootstrap address and one bootstrap room on both sides.
#[tokio::test]
async fn responses_in_pd_mode_reach_both_sides_with_one_bootstrap_room() {
    for stream in [false, true] {
        let prefill = MockWorker::start(vec![]).await;
        prefill.set_server_info(json!({"served_model_name": "tiny", "disaggregation_mode": "prefill",
                                       "disaggregation_bootstrap_port": 8997}));
        let decode = ok_worker(stream).await;
        decode.set_server_info(json!({"served_model_name": "tiny", "disaggregation_mode": "decode"}));
        let ctx = router_ctx(&[&prefill.url, &decode.url], 1, false).await;
        let label = format!("stream={stream}");
        let response = responses_request(&ctx, stream).await;
        assert_completed(response, stream, &label);
        let parse = |b: Bytes| serde_json::from_slice::<Value>(&b).expect("body must be JSON");
        let p = parse(await_captured_body(&prefill, Duration::from_secs(2), "prefill").await);
        let d = parse(await_captured_body(&decode, Duration::from_secs(2), "decode").await);
        for (side, body) in [("prefill", &p), ("decode", &d)] {
            let last = body["messages"].as_array().and_then(|m| m.last()).cloned();
            assert_eq!(last.as_ref().map(|m| m["role"].clone()), Some(json!("user")), "{label} {side}: {body}");
            assert_eq!(body["bootstrap_host"], "127.0.0.1", "{label} {side}: {body}");
            assert_eq!(body["bootstrap_port"], 8997, "{label} {side}: {body}");
        }
        let room = p["bootstrap_room"].as_u64().expect("prefill body missing bootstrap_room");
        assert!(room <= i64::MAX as u64, "{label}: bootstrap_room {room} exceeds 63 bits");
        assert_eq!(p["bootstrap_room"], d["bootstrap_room"], "{label}: one room for both sides");
    }
}
