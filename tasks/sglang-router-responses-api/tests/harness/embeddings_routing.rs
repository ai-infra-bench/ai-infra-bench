// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The router's Base tests of OpenAI `/v1/embeddings`, SGLang's `/v1/classify`
//! (`tests/proxy/embeddings_routing.rs`) and SGLang's `/v1/rerank`
//! (`tests/proxy/rerank_routing.rs`), run against the router process. Left out:
//! `embeddings_route_text_to_the_worker_caching_its_prefix`, which seeds the router's KV tree in
//! process.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::cache_aware_fixture::{
    is_engine_shaped_rid, radix_router, Mode, HI_IDS, MODEL, YO_IDS,
};
use crate::common::mock_worker::MockWorker;

#[tokio::test]
async fn embeddings_forward_text_as_input_ids() {
    let engine = MockWorker::start(vec![]).await;
    let router = radix_router(&[(&engine, Mode::Plain)]).await;

    let body = json!({"model": MODEL, "input": "hi"});
    let (_, _, reply) = router.send("POST", "/v1/embeddings", Some(body), &[]).await;
    let response: Value = serde_json::from_slice(&reply).unwrap();
    assert_eq!(response["data"][0]["embedding"], json!([0.5]));
    // A single prompt also gets an rid for abort-on-disconnect.
    let forwarded = engine.captured_json().await;
    assert_eq!(forwarded["input"], json!(HI_IDS));
    assert!(forwarded["rid"].as_str().is_some_and(is_engine_shaped_rid));

    // A batch needs a list of rids, so none is minted.
    let body = json!({"model": MODEL, "input": ["hi", "yo"]});
    router.send("POST", "/v1/embeddings", Some(body), &[]).await;
    let expected = json!({"model": MODEL, "input": [HI_IDS, YO_IDS]});
    assert_eq!(engine.captured_json().await, expected);
}

#[tokio::test]
async fn classify_forwards_token_ids_for_one_prompt_only() {
    let engine = MockWorker::start(vec![]).await;
    let router = radix_router(&[(&engine, Mode::Plain)]).await;
    // `ClassifyRequest` takes no batch of token-ID lists.
    for (input, forwarded) in [
        (json!("hi"), json!(HI_IDS)),
        (json!(["hi", "yo"]), json!(["hi", "yo"])),
    ] {
        let body = json!({"model": MODEL, "input": input});
        let (status, _, _) = router.send("POST", "/v1/classify", Some(body), &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engine.captured_json().await["input"], forwarded);
    }
}

#[tokio::test]
async fn embeddings_reject_prefill_decode_workers_for_any_model() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let router = radix_router(&[(&prefill, Mode::Prefill), (&decode, Mode::Decode)]).await;

    for model in [MODEL, "other"] {
        let body = json!({"model": model, "input": "hi"});
        let (status, _, _) = router.send("POST", "/v1/embeddings", Some(body), &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{model}");
    }
    assert!(prefill.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn rerank_forwards_put_and_rejects_prefill_decode_workers() {
    let (engine, prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let body = json!({"query": "hi", "documents": ["yo", [{"type": "text", "text": "x"}]]});

    let plain = radix_router(&[(&engine, Mode::Plain)]).await;
    let (_, _, reply) = plain
        .send("PUT", "/v1/rerank", Some(body.clone()), &[])
        .await;
    assert_eq!(
        reply,
        json!([{"score": 0.5, "index": 0}]).to_string().as_bytes()
    );
    assert_eq!(engine.captured_json().await, body);

    let pd = radix_router(&[(&prefill, Mode::Prefill), (&decode, Mode::Decode)]).await;
    let (status, _, _) = pd.send("PUT", "/v1/rerank", Some(body), &[]).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(prefill.captured.lock().unwrap().last_body.is_none());
}
