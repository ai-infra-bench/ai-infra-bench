// Hidden routing tests for POST /v1/responses: a Responses request is routed like
// /v1/chat/completions (retries on another worker, PD dispatch with bootstrap fields).
// The setup follows the router's own retry.rs and pd_bootstrap_injection.rs tests.

use crate::common::mock_worker::MockWorker;
use crate::common::streaming::collect_body;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use bytes::Bytes;
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower::ServiceExt;

fn config(max_attempts: u32) -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: "tiny".into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
            disable_input_ids_forwarding: false,
            tokenizer: Default::default(),
            policy: PolicyKind::RoundRobin,
            decode_policy: Default::default(),
            dp_aware: false,
            dp_rank_policy: Default::default(),
            decode_dp_rank_policy: None,
            bucket_config: None,
            reorg_buckets: None,
            reorg_admission: Default::default(),
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig {
            max_attempts: NonZeroU32::new(max_attempts).unwrap(),
            ..Default::default()
        },
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn spec(id: &str, url: &str, mode: WorkerMode) -> WorkerSpec {
    WorkerSpec {
        id: WorkerId(id.into()),
        url: url.into(),
        mode,
        model_ids: vec![ModelId("tiny".into())],
        bootstrap_port: (mode == WorkerMode::Prefill).then_some(8997),
        ..Default::default()
    }
}

/// A router over `workers`, with legacy round-robin or reorg power-of-two routing.
fn router_ctx(
    workers: &[(&str, &str, WorkerMode)],
    max_attempts: u32,
    reorg: bool,
) -> Arc<AppContext> {
    let mut cfg = config(max_attempts);
    if reorg {
        cfg.model.policy = PolicyKind::PowerOfTwo;
    }
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for (id, url, mode) in workers {
        registry.add(spec(id, url, *mode)).unwrap();
    }
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let mut ctx = AppContext::new(cfg, tokenizers, proxy, registry, policies);
    if reorg {
        let state = sgl_router::state::kv_events::KvEventIndex::new();
        let (resolver, _) =
            sgl_router::policies_reorg::factory::build_resolver(&ctx.config.model, &state, None)
                .unwrap();
        ctx.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    }
    Arc::new(ctx)
}

fn responses_request(stream: bool) -> Request<Body> {
    Request::post("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(json!({"model": "tiny", "input": "hi", "stream": stream}).to_string()))
        .unwrap()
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
async fn assert_completed(response: axum::response::Response, stream: bool, label: &str) {
    assert_eq!(response.status(), StatusCode::OK, "{label}");
    let body = collect_body(response.into_body()).await;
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

fn retries(ctx: &AppContext) -> u64 {
    let metrics = ctx.metrics.render();
    metrics
        .lines()
        .find_map(|line| line.strip_prefix(r#"sgl_router_retries_total{model_id="tiny"} "#))
        .map_or(0, |count| count.parse().unwrap())
}

/// A URL nothing listens on, so a dispatch to it fails to connect.
async fn dead_url() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    format!("http://{}", listener.local_addr().unwrap())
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
            let dead = dead_url().await;
            let ctx = router_ctx(
                &[
                    ("ok", &ok.url, WorkerMode::Plain),
                    ("unavailable", &unavailable.url, WorkerMode::Plain),
                    ("dead", &dead, WorkerMode::Plain),
                ],
                3,
                reorg,
            );
            let app = build_router(ctx.clone());
            let label = format!("reorg={reorg} stream={stream}");
            for _ in 0..50 {
                let response = app.clone().oneshot(responses_request(stream)).await.unwrap();
                assert_completed(response, stream, &label).await;
                if hit(&unavailable) && retries(&ctx) >= 2 {
                    break;
                }
            }
            assert!(hit(&unavailable), "{label}: 503 worker never picked");
            assert!(retries(&ctx) >= 2, "{label}: retries {}", retries(&ctx));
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
        let decode = ok_worker(stream).await;
        let ctx = router_ctx(
            &[
                ("p1", &prefill.url, WorkerMode::Prefill),
                ("d1", &decode.url, WorkerMode::Decode),
            ],
            1,
            false,
        );
        let label = format!("stream={stream}");
        let response = build_router(ctx).oneshot(responses_request(stream)).await.unwrap();
        assert_completed(response, stream, &label).await;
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
