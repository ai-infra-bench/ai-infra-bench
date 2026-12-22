// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/responses` end to end.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::mock_worker::MockWorker;
use crate::common::router::Router;

const MODEL: &str = "tiny";

async fn build_ctx(url: String) -> Router {
    Router::start(&[&url], &[]).await
}

async fn post(ctx: Router, path: &str, body: Value) -> (StatusCode, String, Vec<u8>) {
    ctx.send("POST", path, Some(body), &[]).await
}

fn captured(mock: &MockWorker) -> Value {
    let b = mock.captured.lock().unwrap().last_body.clone().unwrap();
    serde_json::from_slice(&b).unwrap()
}

#[tokio::test]
async fn buffered_response_object() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone()).await;
    let (status, ct, body) = post(
        ctx,
        "/v1/responses",
        json!({"model": MODEL, "input": "reply OK", "instructions": "be brief",
               "max_output_tokens": 512}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(ct.starts_with("application/json"));
    let r: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(r["object"], "response");
    assert!(r["id"].as_str().is_some_and(|s| !s.is_empty()), "{r}");
    assert_eq!(r["model"], MODEL);
    assert_eq!(r["status"], "completed");
    assert_eq!(r["instructions"], "be brief");
    assert_eq!(r["max_output_tokens"], 512);
    assert_eq!(r["output"][0]["type"], "message");
    assert_eq!(r["output"][0]["content"][0]["text"], "ok");

    let sent = captured(&mock);
    assert_eq!(
        crate::responses_parity::norm_messages(&sent["messages"]),
        json!([{"role": "system", "content": "be brief"},
               {"role": "user", "content": "reply OK"}])
    );
    // Either chat field caps the generation the same way.
    let cap = sent.get("max_completion_tokens").or_else(|| sent.get("max_tokens"));
    assert_eq!(cap, Some(&json!(512)), "{sent}");
}

#[tokio::test]
async fn streaming_event_sequence() {
    let mock = MockWorker::start(vec![
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"hm\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{\"con",
        "tent\":\"K\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"tiny\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let ctx = build_ctx(mock.url.clone()).await;
    let (status, ct, body) = post(
        ctx,
        "/v1/responses",
        json!({"model": MODEL, "input": "reply OK", "stream": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/event-stream"), "{ct}");

    let text = String::from_utf8(body).unwrap();
    let events: Vec<(String, Value)> = text
        .split("\n\n")
        .filter(|b| !b.is_empty())
        .map(|b| {
            let mut l = b.lines();
            let ev = l
                .next()
                .unwrap()
                .strip_prefix("event: ")
                .unwrap()
                .to_owned();
            let data =
                serde_json::from_str(l.next().unwrap().strip_prefix("data: ").unwrap()).unwrap();
            (ev, data)
        })
        .collect();
    for (i, (ev, data)) in events.iter().enumerate() {
        assert_eq!(data["type"], ev.as_str());
        assert_eq!(data["sequence_number"], i as u64);
    }
    assert_eq!(events[0].0, "response.created");
    assert_eq!(events[1].0, "response.in_progress");
    let deltas: String = events
        .iter()
        .filter(|(e, _)| e == "response.output_text.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap())
        .collect();
    assert_eq!(deltas, "OK");
    let (last, done) = events.last().unwrap();
    assert_eq!(last, "response.completed");
    assert_eq!(done["response"]["output"][0]["type"], "reasoning");
    assert_eq!(done["response"]["output"][1]["content"][0]["text"], "OK");
    assert_eq!(done["response"]["usage"]["total_tokens"], 8);
    assert!(!text.contains("[DONE]"));

    assert_eq!(captured(&mock)["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn engine_error_is_rewrapped() {
    let mock = MockWorker::start_returning_error(
        StatusCode::BAD_REQUEST,
        json!({"object": "error", "message": "invalid json_schema", "type": "BadRequestError",
               "param": null, "code": 400}),
    )
    .await;
    let ctx = build_ctx(mock.url.clone()).await;
    let (status, _, body) = post(
        ctx,
        "/v1/responses",
        json!({"model": MODEL, "input": "x"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["message"], "invalid json_schema");
}

#[tokio::test]
async fn router_side_rejections_are_structured() {
    let mock = MockWorker::start(vec![]).await;
    for (req, want) in [
        (
            json!({"model": MODEL, "input": "x", "previous_response_id": "resp_1"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"model": MODEL, "input": "x", "include": ["message.output_text.logprobs"]}),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let (status, _, body) =
            post(build_ctx(mock.url.clone()).await, "/v1/responses", req.clone()).await;
        assert_eq!(status, want, "{req}");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(!v["error"]["message"].as_str().unwrap().is_empty(), "{req}");
    }
    assert!(
        mock.captured.lock().unwrap().last_body.is_none(),
        "rejected requests must not reach the engine"
    );
}

#[tokio::test]
async fn truncated_upstream_reply_is_502() {
    let mock = MockWorker::start_returning_partial_body(
        StatusCode::OK,
        br#"{"choices": [{"message": {"content": "cut"#,
    )
    .await;
    let (status, _, body) = post(
        build_ctx(mock.url.clone()).await,
        "/v1/responses",
        json!({"model": MODEL, "input": "x"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], "server_error");
}

/// The router's own body limit answers before any handler, and in the same envelope.
#[tokio::test]
async fn oversized_body_uses_the_openai_envelope() {
    let mock = MockWorker::start(vec![]).await;
    // Base's `sgl_router::server::routes::chat::MAX_CHAT_BODY_BYTES`.
    let big = "x".repeat(32 << 20);
    let (status, _, body) = post(
        build_ctx(mock.url.clone()).await,
        "/v1/responses",
        json!({"model": MODEL, "input": big}),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    assert_eq!(v["error"]["type"], "invalid_request_error", "{}", String::from_utf8_lossy(&body));
    assert!(v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()), "{v}");
}
