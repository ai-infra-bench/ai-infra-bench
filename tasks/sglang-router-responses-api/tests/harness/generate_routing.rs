// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The router's Base `/generate` tests (`tests/proxy/generate_routing.rs`), run against the router
//! process. Left out: `generate_routes_text_to_the_worker_caching_its_prefix`, which seeds the
//! router's KV tree in process.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::cache_aware_fixture::{is_engine_shaped_rid, radix_router, Mode, HI_IDS};
use crate::common::mock_worker::MockWorker;
use crate::common::streaming::parse_sse_data;

#[tokio::test]
async fn generate_forwards_text_as_input_ids_and_the_engine_response() {
    let engine = MockWorker::start(vec![]).await;
    let router = radix_router(&[(&engine, Mode::Plain)]).await;
    let sent = json!({"text": "hi", "sampling_params": {"max_new_tokens": 8}});

    let (status, _, body) = router.send("POST", "/generate", Some(sent), &[]).await;
    assert_eq!(status, StatusCode::OK);
    let response: Value = serde_json::from_slice(&body).unwrap();

    // `text` becomes `input_ids`, and an rid is added for abort-on-disconnect.
    let mut forwarded = engine.captured_json().await;
    let rid = forwarded.as_object_mut().unwrap().remove("rid").unwrap();
    assert!(rid.as_str().is_some_and(is_engine_shaped_rid));
    let expected = json!({"input_ids": HI_IDS, "sampling_params": {"max_new_tokens": 8}});
    assert_eq!(forwarded, expected);
    assert_eq!(response["meta_info"]["id"], rid);
}

#[tokio::test]
async fn generate_accepts_put_and_keeps_caller_inputs() {
    let engine = MockWorker::start(vec![]).await;
    let router = radix_router(&[(&engine, Mode::Plain)]).await;
    let sent = json!({"input_ids": [[1], [2]], "rid": ["r0", "r1"]});

    let (status, _, _) = router
        .send("PUT", "/generate", Some(sent.clone()), &[])
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(engine.captured_json().await, sent);
}

#[tokio::test]
async fn generate_streams_engine_events_through() {
    let engine = MockWorker::start(vec!["data: {\"text\":\"ok\"}\n\n", "data: [DONE]\n\n"]).await;
    let router = radix_router(&[(&engine, Mode::Plain)]).await;

    let body = json!({"text": "hi", "stream": true});
    let (_, content_type, reply) = router.send("POST", "/generate", Some(body), &[]).await;
    assert_eq!(content_type, "text/event-stream; charset=utf-8");
    assert_eq!(parse_sse_data(&reply), ["{\"text\":\"ok\"}", "[DONE]"]);
}

#[tokio::test]
async fn pd_generate_sends_one_bootstrap_room_to_both_workers() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let router = radix_router(&[(&prefill, Mode::Prefill), (&decode, Mode::Decode)]).await;

    let (status, _, _) = router
        .send("POST", "/generate", Some(json!({"text": "hi"})), &[])
        .await;
    assert_eq!(status, StatusCode::OK);
    let (p, d) = (prefill.captured_json().await, decode.captured_json().await);
    assert_eq!(p, d);
    assert_eq!(p["bootstrap_port"], 8997);
}

/// Under PD only prefill computes the prompt, so a non-streaming `/generate`
/// asking for logprobs gets prefill's input logprobs before decode's.
#[tokio::test]
async fn pd_generate_merges_prefill_input_logprobs() {
    let answer =
        |logprobs: Value| json!({"text": "ok", "meta_info": {"input_token_logprobs": logprobs}});
    let prefill = MockWorker::start_returning_error(
        StatusCode::OK,
        answer(json!([[null, 1, null], [-0.5, 2, null]])),
    )
    .await;
    let decode =
        MockWorker::start_returning_error(StatusCode::OK, answer(json!([[-0.25, 3, null]]))).await;
    let router = radix_router(&[(&prefill, Mode::Prefill), (&decode, Mode::Decode)]).await;

    for (return_logprob, expected) in [
        (
            true,
            json!([[null, 1, null], [-0.5, 2, null], [-0.25, 3, null]]),
        ),
        (false, json!([[-0.25, 3, null]])),
    ] {
        let body = json!({"input_ids": [1, 2, 3], "return_logprob": return_logprob});
        let (status, _, reply) = router.send("POST", "/generate", Some(body), &[]).await;
        assert_eq!(status, StatusCode::OK);
        let response: Value = serde_json::from_slice(&reply).unwrap();
        assert_eq!(
            response["meta_info"]["input_token_logprobs"], expected,
            "return_logprob={return_logprob}"
        );
    }
}
