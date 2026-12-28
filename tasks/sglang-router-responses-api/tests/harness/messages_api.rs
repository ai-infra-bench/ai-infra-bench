// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The router's Base `/v1/messages` tests (`tests/proxy/messages_api.rs`), run against the router
//! process. `/v1/messages` converts chat replies the way `/v1/responses` does and must keep
//! working unchanged. Left out: `minimax_m31_count_tokens_matches_generation_effort`, whose
//! fixture lives outside the router's test tree.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::mock_worker::MockWorker;
use crate::common::router::{make_readable, router_readable_dir, tiny_tokenizer, Router};

const MODEL: &str = "tiny";

async fn build_ctx(url: String) -> Router {
    Router::start(&[&url], &[]).await
}

async fn post(ctx: &Router, path: &str, body: Value) -> (StatusCode, String, Vec<u8>) {
    ctx.send("POST", path, Some(body), &[("anthropic-version", "2023-06-01")])
        .await
}

fn captured(mock: &MockWorker) -> Option<Value> {
    let b = mock.captured.lock().unwrap().last_body.clone()?;
    Some(serde_json::from_slice(&b).unwrap())
}

fn assert_anthropic_error(body: &[u8], want_type: &str) {
    let v: Value = serde_json::from_slice(body).expect("error body is JSON");
    assert_eq!(v["type"], "error", "{v}");
    assert_eq!(v["error"]["type"], want_type, "{v}");
    assert!(!v["error"]["message"].as_str().unwrap().is_empty(), "{v}");
}

fn sse_events(body: &[u8]) -> Vec<(String, Value)> {
    std::str::from_utf8(body)
        .unwrap()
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
        .collect()
}

#[tokio::test]
async fn buffered_message() {
    let mock = MockWorker::start(vec![]).await;
    let (status, ct, body) = post(
        &build_ctx(mock.url.clone()).await,
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 512, "system": [{"type": "text", "text": "be brief"}],
               "messages": [{"role": "user", "content": [{"type": "text", "text": "reply OK"}]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(ct.starts_with("application/json"));
    let m: Value = serde_json::from_slice(&body).unwrap();
    assert!(m["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(m["type"], "message");
    assert_eq!(m["role"], "assistant");
    assert_eq!(m["model"], MODEL);
    assert_eq!(m["content"], json!([{"type": "text", "text": "ok"}]));
    assert_eq!(m["stop_reason"], "end_turn");
    assert!(m["usage"]["input_tokens"].is_u64());
    assert!(m["usage"]["output_tokens"].is_u64());

    let sent = captured(&mock).unwrap();
    assert_eq!(
        sent["messages"],
        json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "reply OK"}])
    );
    assert_eq!(sent["max_tokens"], 512);
    assert!(sent.get("system").is_none());
}

#[tokio::test]
async fn streaming_event_sequence() {
    let mock = MockWorker::start(vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1}}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"con",
        "tent\":\"K\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let (status, ct, body) = post(
        &build_ctx(mock.url.clone()).await,
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 512, "stream": true,
               "messages": [{"role": "user", "content": "reply OK"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/event-stream"), "{ct}");
    let events = sse_events(&body);
    let text = String::from_utf8(body).unwrap();
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    for (ev, data) in &events {
        assert_eq!(data["type"], ev.as_str());
    }
    assert_eq!(events[0].1["message"]["usage"]["input_tokens"], 9);
    assert_eq!(events[5].1["delta"]["stop_reason"], "end_turn");
    assert_eq!(events[5].1["usage"]["output_tokens"], 2);
    assert!(!text.contains("[DONE]"));

    let sent = captured(&mock).unwrap();
    assert_eq!(
        sent["stream_options"],
        json!({"include_usage": true, "continuous_usage_stats": true})
    );
}

#[tokio::test]
async fn a_malformed_chunk_ends_the_stream_well_formed() {
    let mock = MockWorker::start(vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1}}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"con\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let (status, _, body) = post(
        &build_ctx(mock.url.clone()).await,
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 512, "stream": true,
               "messages": [{"role": "user", "content": "reply OK"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = sse_events(&body);
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "error",
            "message_stop",
        ]
    );
    assert_eq!(events[4].1["error"]["type"], "api_error");
}

#[tokio::test]
async fn engine_error_is_rewrapped() {
    let mock = MockWorker::start_returning_error(
        StatusCode::BAD_REQUEST,
        json!({"object": "error", "message": "invalid json_schema", "type": "BadRequestError",
               "param": null, "code": 400}),
    )
    .await;
    let (status, _, body) = post(
        &build_ctx(mock.url.clone()).await,
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "x"}],
               "output_config": {"format": {"type": "json_schema", "schema": "nope"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_anthropic_error(&body, "invalid_request_error");
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["message"], "invalid json_schema");
}

#[tokio::test]
async fn router_side_rejections_use_the_anthropic_envelope() {
    let mock = MockWorker::start(vec![]).await;
    for req in [
        json!({"model": MODEL, "max_tokens": 16, "messages": []}),
        json!({"model": MODEL, "max_tokens": 16, "messages": [{"content": "x"}]}),
        json!({"model": MODEL, "messages": [{"role": "user", "content": "x"}]}),
    ] {
        let (status, _, body) =
            post(&build_ctx(mock.url.clone()).await, "/v1/messages", req.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{req}");
        assert_anthropic_error(&body, "invalid_request_error");
    }
    assert!(
        captured(&mock).is_none(),
        "rejected requests must not reach the engine"
    );
}

#[tokio::test]
async fn count_tokens() {
    let mock = MockWorker::start(vec![]).await;
    let dir = router_readable_dir();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy(tiny_tokenizer(), &tokenizer).unwrap();
    // Known by its markers as Qwen3.8, which renders a system message only
    // first, as in SGLang; other templates demote a later one to a user turn.
    let template = "{# <function= <parameter= preserve_thinking Reasoning effort is set to #}\
        {% for m in messages %}<|im_start|>{{ m.role }}:{{ m.content }};{% endfor %}";
    let config = dir.path().join("tokenizer_config.json");
    std::fs::write(&config, json!({ "chat_template": template }).to_string()).unwrap();
    make_readable(&tokenizer);
    make_readable(&config);
    let req = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello world"}]});

    // Any `model` name counts with the served model's tokenizer.
    let ctx = Router::start(
        &[&mock.url],
        &["--tokenizer-path", tokenizer.to_str().unwrap()],
    )
    .await;
    for model in [MODEL, "no-such-model"] {
        let mut req = req.clone();
        req["model"] = json!(model);
        let (status, _, body) = post(&ctx, "/v1/messages/count_tokens", req).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["input_tokens"].as_u64().unwrap() > 0, "{model}: {v}");
    }

    // The worker does not report rendering a later system message, so an
    // inline system turn is lifted to the front and the template accepts it.
    let inline_system = json!({"model": MODEL, "messages": [
        {"role": "user", "content": "hello"},
        {"role": "system", "content": "env"},
        {"role": "user", "content": "world"},
    ]});
    let (status, _, body) = post(&ctx, "/v1/messages/count_tokens", inline_system).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));

    // Without a chat template there is no exact count, and no raw-text guess.
    let (status, _, body) = post(
        &build_ctx(mock.url.clone()).await,
        "/v1/messages/count_tokens",
        req,
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_anthropic_error(&body, "api_error");
    assert!(
        captured(&mock).is_none(),
        "count_tokens is answered by the router"
    );
}

/// An inline system turn reaches the engine in place only when every worker
/// reports a template that renders it there; one that does not lifts it.
#[tokio::test]
async fn inline_system_turns_follow_every_workers_template() {
    let req = json!({"model": MODEL, "max_tokens": 8, "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": "env"},
        {"role": "user", "content": "b"},
    ]});
    let in_place = req["messages"].clone();
    let lifted = json!([
        {"role": "system", "content": "env"},
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
    ]);
    for (reports, want) in [(&[true][..], in_place), (&[true, false], lifted)] {
        let mut mocks = Vec::new();
        for &supports_inline_system in reports {
            let mock = MockWorker::start(vec![]).await;
            mock.set_server_info(json!({"served_model_name": MODEL,
                                        "supports_inline_system": supports_inline_system}));
            mocks.push(mock);
        }
        let urls: Vec<&str> = mocks.iter().map(|m| m.url.as_str()).collect();
        let ctx = Router::start(&urls, &[]).await;
        let (status, _, body) = post(&ctx, "/v1/messages", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let sent = mocks
            .iter()
            .find_map(captured)
            .expect("one worker served it");
        assert_eq!(sent["messages"], want, "{reports:?}");
    }
}

#[tokio::test]
async fn oversized_body_uses_the_anthropic_envelope() {
    let mock = MockWorker::start(vec![]).await;
    // Base's `sgl_router::server::routes::chat::MAX_CHAT_BODY_BYTES`.
    let big = "x".repeat(32 << 20);
    let (status, _, body) = post(
        &build_ctx(mock.url.clone()).await,
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 16,
               "messages": [{"role": "user", "content": big}]}),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_anthropic_error(&body, "request_too_large");
}
