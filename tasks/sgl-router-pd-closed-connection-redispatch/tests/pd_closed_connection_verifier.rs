// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Representation-agnostic end-to-end verifier for HTTP/1.1 vs h2c closed-connection
//! handling across plain and PD routes. Drives strictly through `build_router(ctx).oneshot(...)`
//! and `GET /metrics` without referencing any internal proxy policy enum or error variant.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::server::conn::http2;
use hyper::service::service_fn;
use hyper::Response as HyperResponse;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::health::circuit_breaker::CircuitBreakerConfig;
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
use std::convert::Infallible;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tower::ServiceExt;

fn pass(case: &str) {
    let nonce = std::env::var("SGL_VERIFIER_NONCE").expect("SGL_VERIFIER_NONCE must be set");
    println!("VERIFIER_PASS:{nonce}:{case}");
}

fn base_config(max_attempts: u32, reorg: bool, stream_after_prefill: bool) -> Config {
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
            policy: if reorg {
                PolicyKind::PowerOfTwo
            } else {
                PolicyKind::RoundRobin
            },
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
            initial_backoff_ms: 0,
            max_backoff_ms: 0,
            stream_after_prefill,
            ..Default::default()
        },
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn worker_spec(id: &str, url: &str, mode: WorkerMode) -> WorkerSpec {
    WorkerSpec {
        id: WorkerId(id.into()),
        url: url.into(),
        mode,
        model_ids: vec![ModelId("tiny".into())],
        bootstrap_port: (mode == WorkerMode::Prefill).then_some(8997),
        ..Default::default()
    }
}

fn build_ctx(
    workers: &[(&str, &str, WorkerMode, WireProtocol)],
    max_attempts: u32,
    reorg: bool,
    cb_threshold: u32,
    request_timeout: Duration,
    stream_after_prefill: bool,
) -> Arc<AppContext> {
    let cfg = base_config(max_attempts, reorg, stream_after_prefill);
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let cb = Some(CircuitBreakerConfig {
        threshold: NonZeroU32::new(cb_threshold).unwrap(),
        cool_down: Duration::from_secs(60),
    });
    for (id, url, mode, protocol) in workers {
        registry
            .add_with_cb(
                worker_spec(id, url, *mode),
                cb.clone(),
                EngineProfile::from(*protocol),
            )
            .unwrap();
    }
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(request_timeout).unwrap());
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

fn chat_req(fields: Value) -> Request<Body> {
    let mut body = fields;
    body["model"] = json!("tiny");
    body["messages"] = json!([{"role": "user", "content": "hi"}]);
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn generate_stream_req() -> Request<Body> {
    let body = json!({
        "text": "hi",
        "stream": true,
        "sampling_params": {"max_new_tokens": 8}
    });
    Request::post("/generate")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn scrape_metrics(ctx: &Arc<AppContext>) -> String {
    let resp = build_router(ctx.clone())
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn metric_value(text: &str, name_and_labels: &str) -> u64 {
    let prefix = format!("{name_and_labels} ");
    text.lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .map_or(0, |v| v.trim().parse().unwrap_or(0))
}

fn closed_count(text: &str, worker_url: &str, action: &str) -> u64 {
    metric_value(
        text,
        &format!(
            r#"sgl_router_worker_closed_connections_total{{worker_url="{worker_url}",action="{action}"}}"#
        ),
    )
}

fn retries_count(text: &str) -> u64 {
    metric_value(text, r#"sgl_router_retries_total{model_id="tiny"}"#)
}

fn cb_state(text: &str, worker_url: &str) -> u64 {
    metric_value(
        text,
        &format!(r#"sgl_router_worker_cb_state{{worker_url="{worker_url}"}}"#),
    )
}

fn has_any_closed_line(text: &str, worker_url: &str) -> bool {
    let needle = format!(r#"sgl_router_worker_closed_connections_total{{worker_url="{worker_url}""#);
    text.lines().any(|line| line.starts_with(&needle))
}

#[derive(Clone)]
struct CapturedReq {
    path: String,
    body: Value,
}

#[derive(Clone, Copy)]
enum CloseBehavior {
    /// Read full request then drop socket (EOF).
    CloseAfterRead,
    /// Drop socket without reading (causes TCP RST).
    ResetUnread,
    /// Sleep `delay`, then respond.
    Delay(Duration),
    /// Respond immediately.
    Ok,
}

struct ScriptedHttp1Worker {
    url: String,
    accepted: Arc<AtomicUsize>,
    requests: Arc<Mutex<Vec<CapturedReq>>>,
    aborts: Arc<Mutex<Vec<Value>>>,
}

impl ScriptedHttp1Worker {
    async fn start(
        first_n_behavior: CloseBehavior,
        close_count: usize,
        after_behavior: CloseBehavior,
        streaming: bool,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let accepted = Arc::new(AtomicUsize::new(0));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let aborts = Arc::new(Mutex::new(Vec::new()));

        let accepted_c = Arc::clone(&accepted);
        let requests_c = Arc::clone(&requests);
        let aborts_c = Arc::clone(&aborts);

        tokio::spawn(async move {
            let mut non_abort_idx = 0usize;
            while let Ok((mut socket, _)) = listener.accept().await {
                accepted_c.fetch_add(1, Ordering::SeqCst);
                let requests_t = Arc::clone(&requests_c);
                let aborts_t = Arc::clone(&aborts_c);
                // Peek the first bytes quickly to distinguish /abort_request from inference requests
                // when we might reset unread inference connections.
                if matches!(first_n_behavior, CloseBehavior::ResetUnread)
                    && non_abort_idx < close_count
                {
                    let mut peek_buf = [0u8; 64];
                    if let Ok(n) = socket.peek(&mut peek_buf).await {
                        let head = String::from_utf8_lossy(&peek_buf[..n]);
                        if head.starts_with("POST /abort_request ") {
                            let _ = handle_abort_only(&mut socket, &aborts_t).await;
                            continue;
                        }
                    }
                    non_abort_idx += 1;
                    // Dropping the socket with unread data sends TCP RST on Linux.
                    drop(socket);
                    continue;
                }

                // Otherwise read the full HTTP/1.1 request.
                let Some((path, body_bytes)) = read_http1_request(&mut socket).await else {
                    continue;
                };
                let parsed: Value = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
                if path == "/abort_request" {
                    aborts_t.lock().unwrap().push(parsed);
                    let resp = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    continue;
                }

                let idx = non_abort_idx;
                non_abort_idx += 1;
                requests_t.lock().unwrap().push(CapturedReq {
                    path: path.clone(),
                    body: parsed,
                });

                let behavior = if idx < close_count {
                    first_n_behavior
                } else {
                    after_behavior
                };
                match behavior {
                    CloseBehavior::CloseAfterRead | CloseBehavior::ResetUnread => {
                        drop(socket);
                    }
                    CloseBehavior::Delay(d) => {
                        tokio::spawn(async move {
                            tokio::time::sleep(d).await;
                            write_ok_response(&mut socket, streaming).await;
                        });
                    }
                    CloseBehavior::Ok => {
                        tokio::spawn(async move {
                            write_ok_response(&mut socket, streaming).await;
                        });
                    }
                }
            }
        });

        Self {
            url,
            accepted,
            requests,
            aborts,
        }
    }

    async fn wait_for_aborts(&self, expected: usize) -> Vec<Value> {
        let start = Instant::now();
        loop {
            let current = self.aborts.lock().unwrap().clone();
            if current.len() >= expected {
                return current;
            }
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "timed out waiting for {expected} aborts; got {}",
                current.len()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    async fn wait_for_requests(&self, expected: usize) -> Vec<CapturedReq> {
        let start = Instant::now();
        loop {
            let current = self.requests.lock().unwrap().clone();
            if current.len() >= expected {
                return current;
            }
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "timed out waiting for {expected} requests; got {}",
                current.len()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

async fn read_http1_request(socket: &mut tokio::net::TcpStream) -> Option<(String, Vec<u8>)> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end = loop {
        match socket.read(&mut buf).await {
            Ok(0) | Err(_) => return None,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
        }
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let first_line = head.lines().next()?;
    let path = first_line.split_whitespace().nth(1)?.to_string();
    let length: usize = head
        .lines()
        .find_map(|line| {
            let lower = line.to_ascii_lowercase();
            lower
                .strip_prefix("content-length:")
                .map(|v| v.trim().parse().unwrap_or(0))
        })
        .unwrap_or(0);
    while raw.len() < header_end + 4 + length {
        match socket.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
        }
    }
    let body_end = (header_end + 4 + length).min(raw.len());
    Some((path, raw[header_end + 4..body_end].to_vec()))
}

async fn handle_abort_only(
    socket: &mut tokio::net::TcpStream,
    aborts: &Arc<Mutex<Vec<Value>>>,
) -> Option<()> {
    let (_path, body_bytes) = read_http1_request(socket).await?;
    let parsed: Value = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
    aborts.lock().unwrap().push(parsed);
    let resp = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
    let _ = socket.write_all(resp.as_bytes()).await;
    Some(())
}

async fn write_ok_response(socket: &mut tokio::net::TcpStream, streaming: bool) {
    if streaming {
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream; charset=utf-8\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n";
        let _ = socket.write_all(head.as_bytes()).await;
        let chunk1 = "data: {\"id\":\"chatcmpl-t\",\"object\":\"chat.completion.chunk\",\"model\":\"tiny\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n";
        let chunk2 = "data: [DONE]\n\n";
        let frame1 = format!("{:x}\r\n{chunk1}\r\n", chunk1.len());
        let frame2 = format!("{:x}\r\n{chunk2}\r\n0\r\n\r\n", chunk2.len());
        let _ = socket.write_all(frame1.as_bytes()).await;
        let _ = socket.write_all(frame2.as_bytes()).await;
    } else {
        let answer = json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "tiny",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "meta_info": {"id": "r", "finish_reason": {"type": "stop"}}
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{answer}",
            answer.len()
        );
        let _ = socket.write_all(response.as_bytes()).await;
    }
}

/// Start an HTTP/1.1 streaming decode worker that sends 200 SSE headers immediately,
/// sleeps `body_delay`, then emits chunks.
async fn start_immediate_sse_worker(
    body_delay: Duration,
) -> (String, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let bodies_c = Arc::clone(&bodies);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let bodies_t = Arc::clone(&bodies_c);
            tokio::spawn(async move {
                let Some((path, raw_body)) = read_http1_request(&mut socket).await else {
                    return;
                };
                if path == "/abort_request" {
                    let resp = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }
                let parsed: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
                bodies_t.lock().unwrap().push(parsed);
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream; charset=utf-8\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n";
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.flush().await;
                tokio::time::sleep(body_delay).await;
                let chunk1 = "data: {\"text\":\"ok\"}\n\n";
                let chunk2 = "data: [DONE]\n\n";
                let frame1 = format!("{:x}\r\n{chunk1}\r\n", chunk1.len());
                let frame2 = format!("{:x}\r\n{chunk2}\r\n0\r\n\r\n", chunk2.len());
                let _ = socket.write_all(frame1.as_bytes()).await;
                let _ = socket.write_all(frame2.as_bytes()).await;
            });
        }
    });
    (url, bodies)
}

/// Start an HTTP/2-only (h2c) server that reads each request and abruptly drops
/// the TCP connection (EOF/reset, no HTTP/2 RST_STREAM or GOAWAY) so `reqwest`
/// observes a pre-response connection close identical to an engine HTTP worker dying.
async fn start_closing_h2c_worker() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&hits);
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let hits_t = Arc::clone(&hits_c);
            tokio::spawn(async move {
                let drop_conn = Arc::new(tokio::sync::Notify::new());
                let drop_conn_srv = Arc::clone(&drop_conn);
                let conn = http2::Builder::new(TokioExecutor::new()).serve_connection(
                    TokioIo::new(stream),
                    service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                        let hits_s = Arc::clone(&hits_t);
                        let notify = Arc::clone(&drop_conn_srv);
                        async move {
                            if req.uri().path() != "/abort_request" {
                                hits_s.fetch_add(1, Ordering::SeqCst);
                                let _ = req.into_body().collect().await;
                                // Drop the underlying TCP socket immediately with no reply.
                                notify.notify_one();
                                return std::future::pending().await;
                            }
                            Ok::<_, Infallible>(HyperResponse::new(Full::new(Bytes::new())))
                        }
                    }),
                );
                tokio::select! {
                    _ = conn => {}
                    _ = drop_conn.notified() => {}
                }
            });
        }
    });
    (url, hits)
}

/// Start a healthy HTTP/2-only (h2c) server.
#[allow(dead_code)]
async fn start_ok_h2c_worker() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let _ = http2::Builder::new(TokioExecutor::new())
                    .serve_connection(
                        TokioIo::new(stream),
                        service_fn(|_req: hyper::Request<hyper::body::Incoming>| async {
                            Ok::<_, Infallible>(HyperResponse::new(Full::new(Bytes::from_static(
                                b"{\"ok\":true}",
                            ))))
                        }),
                    )
                    .await;
            });
        }
    });
    url
}

#[tokio::test]
async fn plain_http1_closed_is_resent_once_and_hang_times_out() {
    // Close once then succeed: resent once, 200 OK, breaker stays closed, action="resent".
    let w = ScriptedHttp1Worker::start(CloseBehavior::CloseAfterRead, 1, CloseBehavior::Ok, false)
        .await;
    let ctx = build_ctx(
        &[("w", &w.url, WorkerMode::Plain, WireProtocol::Http1)],
        1,
        false,
        1,
        Duration::from_millis(500),
        false,
    );
    let resp = build_router(ctx.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let reqs = w.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2, "expected exact 2 sends on plain close");
    assert_eq!(reqs[0].body, reqs[1].body, "plain resend must replay same body");
    let metrics = scrape_metrics(&ctx).await;
    assert_eq!(retries_count(&metrics), 0);
    assert_eq!(cb_state(&metrics, &w.url), 0);
    assert_eq!(closed_count(&metrics, &w.url, "resent"), 1);
    assert_eq!(closed_count(&metrics, &w.url, "redispatched"), 0);
    assert_eq!(closed_count(&metrics, &w.url, "failed"), 0);

    // Hang past request timeout: NOT resent, 504 Gateway Timeout, no closed-connection counter.
    let hanger = ScriptedHttp1Worker::start(
        CloseBehavior::Delay(Duration::from_secs(5)),
        1,
        CloseBehavior::Ok,
        false,
    )
    .await;
    let ctx_h = build_ctx(
        &[("h", &hanger.url, WorkerMode::Plain, WireProtocol::Http1)],
        1,
        false,
        1,
        Duration::from_millis(200),
        false,
    );
    let resp_h = build_router(ctx_h.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp_h.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(hanger.requests.lock().unwrap().len(), 1);
    let metrics_h = scrape_metrics(&ctx_h).await;
    assert!(!has_any_closed_line(&metrics_h, &hanger.url));
    assert_eq!(cb_state(&metrics_h, &hanger.url), 1);

    // Always closing: exactly 2 sends, 502 Bad Gateway, breaker trips, action="resent" = 1.
    let closer = ScriptedHttp1Worker::start(
        CloseBehavior::CloseAfterRead,
        usize::MAX,
        CloseBehavior::CloseAfterRead,
        false,
    )
    .await;
    let ctx_c = build_ctx(
        &[("c", &closer.url, WorkerMode::Plain, WireProtocol::Http1)],
        1,
        false,
        1,
        Duration::from_millis(500),
        false,
    );
    let resp_c = build_router(ctx_c.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp_c.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(closer.requests.lock().unwrap().len(), 2);
    let metrics_c = scrape_metrics(&ctx_c).await;
    assert_eq!(cb_state(&metrics_c, &closer.url), 1);
    assert_eq!(closed_count(&metrics_c, &closer.url, "resent"), 1);

    pass("plain_http1_closed_is_resent_once_and_hang_times_out");
}

#[tokio::test]
async fn plain_http1_streaming_closed_is_resent_once() {
    let w = ScriptedHttp1Worker::start(CloseBehavior::CloseAfterRead, 1, CloseBehavior::Ok, true)
        .await;
    let ctx = build_ctx(
        &[("w", &w.url, WorkerMode::Plain, WireProtocol::Http1)],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp = build_router(ctx.clone())
        .oneshot(chat_req(json!({"stream": true})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.into_body().collect().await.unwrap();
    let reqs = w.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].body, reqs[1].body);
    let metrics = scrape_metrics(&ctx).await;
    assert_eq!(closed_count(&metrics, &w.url, "resent"), 1);
    assert_eq!(retries_count(&metrics), 0);
    assert_eq!(cb_state(&metrics, &w.url), 0);

    pass("plain_http1_streaming_closed_is_resent_once");
}

#[tokio::test]
async fn pd_decode_closed_once_redispatches_fresh_pair() {
    for reorg in [false, true] {
        let prefill =
            ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
        let decode = ScriptedHttp1Worker::start(
            CloseBehavior::CloseAfterRead,
            1,
            CloseBehavior::Ok,
            false,
        )
        .await;
        let ctx = build_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
                ("d", &decode.url, WorkerMode::Decode, WireProtocol::Http1),
            ],
            1,
            reorg,
            1,
            Duration::from_secs(2),
            false,
        );
        let resp = build_router(ctx.clone())
            .oneshot(chat_req(json!({"stream": false})))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "reorg={reorg}");
        let d_reqs = decode.wait_for_requests(2).await;
        let aborts = decode.wait_for_aborts(1).await;
        assert_eq!(d_reqs.len(), 2, "reorg={reorg}");
        assert_ne!(
            d_reqs[0].body["bootstrap_room"], d_reqs[1].body["bootstrap_room"],
            "reorg={reorg}: duplicate bootstrap_room"
        );
        assert_ne!(
            d_reqs[0].body["rid"], d_reqs[1].body["rid"],
            "reorg={reorg}: duplicate rid"
        );
        assert_eq!(aborts[0]["rid"], d_reqs[0].body["rid"], "reorg={reorg}");
        let p_reqs = prefill.wait_for_requests(2).await;
        assert!(
            p_reqs
                .iter()
                .any(|r| r.body["bootstrap_room"] == d_reqs[1].body["bootstrap_room"]),
            "reorg={reorg}: prefill missing second room"
        );
        let metrics = scrape_metrics(&ctx).await;
        assert_eq!(retries_count(&metrics), 0, "reorg={reorg}");
        assert_eq!(cb_state(&metrics, &decode.url), 0, "reorg={reorg}");
        assert_eq!(closed_count(&metrics, &decode.url, "redispatched"), 1, "reorg={reorg}");
        assert_eq!(closed_count(&metrics, &decode.url, "failed"), 0, "reorg={reorg}");
        assert_eq!(closed_count(&metrics, &decode.url, "resent"), 0, "reorg={reorg}");
    }

    pass("pd_decode_closed_once_redispatches_fresh_pair");
}

#[tokio::test]
async fn pd_decode_reset_once_redispatches_fresh_pair() {
    let prefill =
        ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
    let decode =
        ScriptedHttp1Worker::start(CloseBehavior::ResetUnread, 1, CloseBehavior::Ok, false).await;
    let ctx = build_ctx(
        &[
            ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
            ("d", &decode.url, WorkerMode::Decode, WireProtocol::Http1),
        ],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp = build_router(ctx.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // On ResetUnread the first request was dropped before reading, so decode records only the 2nd body.
    let d_reqs = decode.wait_for_requests(1).await;
    let p_reqs = prefill.wait_for_requests(2).await;
    assert_ne!(
        p_reqs[0].body["bootstrap_room"], p_reqs[1].body["bootstrap_room"],
        "prefill must receive a fresh room after decode TCP reset"
    );
    assert_eq!(d_reqs[0].body["bootstrap_room"], p_reqs[1].body["bootstrap_room"]);
    let aborts = decode.wait_for_aborts(1).await;
    assert_eq!(aborts[0]["rid"], p_reqs[0].body["rid"]);
    let metrics = scrape_metrics(&ctx).await;
    assert_eq!(retries_count(&metrics), 0);
    assert_eq!(cb_state(&metrics, &decode.url), 0);
    assert_eq!(closed_count(&metrics, &decode.url, "redispatched"), 1);
    assert_eq!(closed_count(&metrics, &decode.url, "resent"), 0);

    pass("pd_decode_reset_once_redispatches_fresh_pair");
}

#[tokio::test]
async fn pd_decode_streaming_closed_once_redispatches_fresh_pair() {
    let prefill =
        ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
    let decode =
        ScriptedHttp1Worker::start(CloseBehavior::CloseAfterRead, 1, CloseBehavior::Ok, true).await;
    let ctx = build_ctx(
        &[
            ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
            ("d", &decode.url, WorkerMode::Decode, WireProtocol::Http1),
        ],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp = build_router(ctx.clone())
        .oneshot(chat_req(json!({"stream": true})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.into_body().collect().await.unwrap();
    let d_reqs = decode.wait_for_requests(2).await;
    let aborts = decode.wait_for_aborts(1).await;
    assert_eq!(d_reqs.len(), 2);
    assert_ne!(d_reqs[0].body["bootstrap_room"], d_reqs[1].body["bootstrap_room"]);
    assert_ne!(d_reqs[0].body["rid"], d_reqs[1].body["rid"]);
    assert_eq!(aborts[0]["rid"], d_reqs[0].body["rid"]);
    let metrics = scrape_metrics(&ctx).await;
    assert_eq!(retries_count(&metrics), 0);
    assert_eq!(cb_state(&metrics, &decode.url), 0);
    assert_eq!(closed_count(&metrics, &decode.url, "redispatched"), 1);

    pass("pd_decode_streaming_closed_once_redispatches_fresh_pair");
}

#[tokio::test]
async fn pd_prefill_closed_once_redispatches_fresh_pair() {
    for reorg in [false, true] {
        let prefill = ScriptedHttp1Worker::start(
            CloseBehavior::CloseAfterRead,
            1,
            CloseBehavior::Ok,
            false,
        )
        .await;
        // Delay decode's first response so prefill's close always wins the race before 2xx headers.
        let decode = ScriptedHttp1Worker::start(
            CloseBehavior::Delay(Duration::from_millis(150)),
            1,
            CloseBehavior::Ok,
            false,
        )
        .await;
        let ctx = build_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
                ("d", &decode.url, WorkerMode::Decode, WireProtocol::Http1),
            ],
            1,
            reorg,
            1,
            Duration::from_secs(2),
            false,
        );
        let resp = build_router(ctx.clone())
            .oneshot(chat_req(json!({"stream": false})))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "reorg={reorg}");
        let p_reqs = prefill.wait_for_requests(2).await;
        let aborts = prefill.wait_for_aborts(1).await;
        assert_eq!(p_reqs.len(), 2, "reorg={reorg}");
        assert_ne!(
            p_reqs[0].body["bootstrap_room"], p_reqs[1].body["bootstrap_room"],
            "reorg={reorg}: prefill room must rotate"
        );
        assert_ne!(
            p_reqs[0].body["rid"], p_reqs[1].body["rid"],
            "reorg={reorg}: prefill rid must rotate"
        );
        assert_eq!(aborts[0]["rid"], p_reqs[0].body["rid"], "reorg={reorg}");
        let d_reqs = decode.wait_for_requests(2).await;
        assert!(
            d_reqs
                .iter()
                .any(|r| r.body["bootstrap_room"] == p_reqs[1].body["bootstrap_room"]),
            "reorg={reorg}: decode missing second room"
        );
        let metrics = scrape_metrics(&ctx).await;
        assert_eq!(retries_count(&metrics), 0, "reorg={reorg}");
        assert_eq!(cb_state(&metrics, &prefill.url), 0, "reorg={reorg}");
        assert_eq!(
            closed_count(&metrics, &prefill.url, "redispatched"),
            1,
            "reorg={reorg}"
        );
        assert_eq!(
            closed_count(&metrics, &prefill.url, "failed"),
            0,
            "reorg={reorg}"
        );
        assert_eq!(
            closed_count(&metrics, &prefill.url, "resent"),
            0,
            "reorg={reorg}"
        );
    }

    pass("pd_prefill_closed_once_redispatches_fresh_pair");
}

#[tokio::test]
async fn pd_decode_closed_twice_escalates_and_retries_other_decode() {
    for reorg in [false, true] {
        let prefill =
            ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
        let d_closing = ScriptedHttp1Worker::start(
            CloseBehavior::CloseAfterRead,
            usize::MAX,
            CloseBehavior::CloseAfterRead,
            false,
        )
        .await;
        let d_ok =
            ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
        let ctx = build_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
                (
                    "d-closing",
                    &d_closing.url,
                    WorkerMode::Decode,
                    WireProtocol::Http1,
                ),
                ("d-ok", &d_ok.url, WorkerMode::Decode, WireProtocol::Http1),
            ],
            3,
            reorg,
            1,
            Duration::from_secs(2),
            false,
        );
        let app = build_router(ctx.clone());
        for _ in 0..50 {
            let resp = app
                .clone()
                .oneshot(chat_req(json!({"stream": false})))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "reorg={reorg}");
            if !d_closing.requests.lock().unwrap().is_empty() {
                break;
            }
        }
        let closed_reqs = d_closing.wait_for_requests(2).await;
        let aborts = d_closing.wait_for_aborts(2).await;
        assert_eq!(closed_reqs.len(), 2, "reorg={reorg}: expected exactly 2 legs on closing decode");
        assert_ne!(
            closed_reqs[0].body["bootstrap_room"],
            closed_reqs[1].body["bootstrap_room"]
        );
        for leg in &closed_reqs {
            assert!(
                aborts.iter().any(|a| a["rid"] == leg.body["rid"]),
                "reorg={reorg}: missing abort for closed leg rid {}",
                leg.body["rid"]
            );
        }
        let ok_reqs = d_ok.wait_for_requests(1).await;
        let last_ok = ok_reqs.last().unwrap();
        for leg in &closed_reqs {
            assert_ne!(leg.body["bootstrap_room"], last_ok.body["bootstrap_room"]);
        }
        let target_room = last_ok.body["bootstrap_room"].clone();
        let start = Instant::now();
        loop {
            let p_reqs = prefill.requests.lock().unwrap().clone();
            if p_reqs.iter().any(|r| r.body["bootstrap_room"] == target_room) {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "reorg={reorg}: prefill missing retried room {target_room}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let metrics = scrape_metrics(&ctx).await;
        assert!(retries_count(&metrics) >= 1, "reorg={reorg}");
        assert_eq!(cb_state(&metrics, &d_closing.url), 1, "reorg={reorg}");
        assert_eq!(
            closed_count(&metrics, &d_closing.url, "redispatched"),
            1,
            "reorg={reorg}"
        );
        assert_eq!(
            closed_count(&metrics, &d_closing.url, "failed"),
            1,
            "reorg={reorg}"
        );
    }

    pass("pd_decode_closed_twice_escalates_and_retries_other_decode");
}

#[tokio::test]
async fn pd_decode_closed_twice_1p1d_returns_502_and_trips_breaker() {
    let prefill =
        ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
    let d_closing = ScriptedHttp1Worker::start(
        CloseBehavior::CloseAfterRead,
        usize::MAX,
        CloseBehavior::CloseAfterRead,
        false,
    )
    .await;
    let ctx = build_ctx(
        &[
            ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
            (
                "d-closing",
                &d_closing.url,
                WorkerMode::Decode,
                WireProtocol::Http1,
            ),
        ],
        3,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp = build_router(ctx.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    let closed_reqs = d_closing.wait_for_requests(2).await;
    let aborts = d_closing.wait_for_aborts(2).await;
    assert_eq!(closed_reqs.len(), 2);
    assert_ne!(
        closed_reqs[0].body["bootstrap_room"],
        closed_reqs[1].body["bootstrap_room"]
    );
    for leg in &closed_reqs {
        assert!(aborts.iter().any(|a| a["rid"] == leg.body["rid"]));
    }
    let metrics = scrape_metrics(&ctx).await;
    assert_eq!(retries_count(&metrics), 0);
    assert_eq!(cb_state(&metrics, &d_closing.url), 1);
    assert_eq!(closed_count(&metrics, &d_closing.url, "redispatched"), 1);
    assert_eq!(closed_count(&metrics, &d_closing.url, "failed"), 1);

    pass("pd_decode_closed_twice_1p1d_returns_502_and_trips_breaker");
}

#[tokio::test]
async fn pd_caller_rid_closed_skips_redispatch_and_avoids_pair() {
    for reorg in [false, true] {
        let p1 = ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
        let p2 = ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
        let d_closing = ScriptedHttp1Worker::start(
            CloseBehavior::CloseAfterRead,
            usize::MAX,
            CloseBehavior::CloseAfterRead,
            false,
        )
        .await;
        let d_ok =
            ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
        let ctx = build_ctx(
            &[
                ("p1", &p1.url, WorkerMode::Prefill, WireProtocol::Http1),
                ("p2", &p2.url, WorkerMode::Prefill, WireProtocol::Http1),
                (
                    "d-closing",
                    &d_closing.url,
                    WorkerMode::Decode,
                    WireProtocol::Http1,
                ),
                ("d-ok", &d_ok.url, WorkerMode::Decode, WireProtocol::Http1),
            ],
            3,
            reorg,
            1,
            Duration::from_secs(2),
            false,
        );
        let app = build_router(ctx.clone());
        let mut chosen_rid = String::new();
        for i in 0..50 {
            chosen_rid = format!("caller-rid-{i}");
            let resp = app
                .clone()
                .oneshot(chat_req(json!({"stream": false, "rid": chosen_rid})))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "reorg={reorg}");
            if !d_closing.requests.lock().unwrap().is_empty() {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        let closed_reqs = d_closing.requests.lock().unwrap().clone();
        assert_eq!(
            closed_reqs.len(),
            1,
            "reorg={reorg}: caller rid close must not redispatch"
        );
        assert_eq!(closed_reqs[0].body["rid"], chosen_rid, "reorg={reorg}");
        assert!(
            d_closing.aborts.lock().unwrap().is_empty(),
            "reorg={reorg}: caller rid must never be aborted"
        );
        assert!(
            p1.aborts.lock().unwrap().is_empty() && p2.aborts.lock().unwrap().is_empty(),
            "reorg={reorg}: caller rid must never abort prefill"
        );
        let ok_reqs = d_ok.requests.lock().unwrap().clone();
        let retried = ok_reqs
            .iter()
            .find(|r| r.body["rid"] == chosen_rid)
            .expect("retry must reach healthy decode with caller rid");
        assert_ne!(
            closed_reqs[0].body["bootstrap_room"], retried.body["bootstrap_room"],
            "reorg={reorg}"
        );
        let p1_reqs = p1.requests.lock().unwrap().clone();
        let p2_reqs = p2.requests.lock().unwrap().clone();
        let p1_has_failed = p1_reqs
            .iter()
            .any(|r| r.body["bootstrap_room"] == closed_reqs[0].body["bootstrap_room"]);
        let p2_has_failed = p2_reqs
            .iter()
            .any(|r| r.body["bootstrap_room"] == closed_reqs[0].body["bootstrap_room"]);
        if p1_has_failed {
            assert!(
                p2_reqs
                    .iter()
                    .any(|r| r.body["bootstrap_room"] == retried.body["bootstrap_room"]),
                "reorg={reorg}: retry must avoid failed pair's prefill p1"
            );
        } else {
            assert!(p2_has_failed);
            assert!(
                p1_reqs
                    .iter()
                    .any(|r| r.body["bootstrap_room"] == retried.body["bootstrap_room"]),
                "reorg={reorg}: retry must avoid failed pair's prefill p2"
            );
        }
        let metrics = scrape_metrics(&ctx).await;
        assert!(retries_count(&metrics) >= 1, "reorg={reorg}");
        assert_eq!(cb_state(&metrics, &d_closing.url), 1, "reorg={reorg}");
        assert_eq!(
            closed_count(&metrics, &d_closing.url, "redispatched"),
            0,
            "reorg={reorg}"
        );
        assert_eq!(
            closed_count(&metrics, &d_closing.url, "failed"),
            1,
            "reorg={reorg}"
        );
    }

    pass("pd_caller_rid_closed_skips_redispatch_and_avoids_pair");
}

#[tokio::test]
async fn pd_caller_rid_closed_1p2d_returns_502_no_abort() {
    let prefill =
        ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
    let d_closing = ScriptedHttp1Worker::start(
        CloseBehavior::CloseAfterRead,
        usize::MAX,
        CloseBehavior::CloseAfterRead,
        false,
    )
    .await;
    let d_ok = ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
    let ctx = build_ctx(
        &[
            ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
            (
                "d-closing",
                &d_closing.url,
                WorkerMode::Decode,
                WireProtocol::Http1,
            ),
            ("d-ok", &d_ok.url, WorkerMode::Decode, WireProtocol::Http1),
        ],
        3,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let app = build_router(ctx.clone());
    let mut saw_502 = false;
    for i in 0..20 {
        let rid = format!("single-prefill-rid-{i}");
        let resp = app
            .clone()
            .oneshot(chat_req(json!({"stream": false, "rid": rid})))
            .await
            .unwrap();
        if !d_closing.requests.lock().unwrap().is_empty() {
            assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
            saw_502 = true;
            break;
        }
    }
    assert!(saw_502, "closing decode was never selected");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(d_closing.requests.lock().unwrap().len(), 1);
    assert!(d_closing.aborts.lock().unwrap().is_empty());
    let metrics = scrape_metrics(&ctx).await;
    assert_eq!(retries_count(&metrics), 0);
    assert_eq!(cb_state(&metrics, &d_closing.url), 1);
    assert_eq!(closed_count(&metrics, &d_closing.url, "redispatched"), 0);
    assert_eq!(closed_count(&metrics, &d_closing.url, "failed"), 1);

    pass("pd_caller_rid_closed_1p2d_returns_502_no_abort");
}

#[tokio::test]
async fn h2c_plain_and_pd_closed_are_ordinary_failures() {
    // Plain h2c close: 1 hit, 502, breaker tripped, NO closed_connections metric line.
    let (plain_url, plain_hits) = start_closing_h2c_worker().await;
    let ctx_plain = build_ctx(
        &[("h2p", &plain_url, WorkerMode::Plain, WireProtocol::H2c)],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp_plain = build_router(ctx_plain.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp_plain.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(plain_hits.load(Ordering::SeqCst), 1);
    let metrics_plain = scrape_metrics(&ctx_plain).await;
    assert_eq!(cb_state(&metrics_plain, &plain_url), 1);
    assert!(!has_any_closed_line(&metrics_plain, &plain_url));

    // PD h2c decode close: 1 hit, 502, breaker tripped, NO closed_connections metric line.
    let prefill =
        ScriptedHttp1Worker::start(CloseBehavior::Ok, 0, CloseBehavior::Ok, false).await;
    let (dec_h2c_url, dec_h2c_hits) = start_closing_h2c_worker().await;
    let ctx_pd = build_ctx(
        &[
            ("p", &prefill.url, WorkerMode::Prefill, WireProtocol::Http1),
            ("dh2", &dec_h2c_url, WorkerMode::Decode, WireProtocol::H2c),
        ],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp_pd = build_router(ctx_pd.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    assert_eq!(resp_pd.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(dec_h2c_hits.load(Ordering::SeqCst), 1);
    let metrics_pd = scrape_metrics(&ctx_pd).await;
    assert_eq!(cb_state(&metrics_pd, &dec_h2c_url), 1);
    assert!(!has_any_closed_line(&metrics_pd, &dec_h2c_url));

    pass("h2c_plain_and_pd_closed_are_ordinary_failures");
}

#[tokio::test]
async fn pd_generate_stream_post_2xx_boundary() {
    // Default (stream_after_prefill = false): decode sends 200 SSE headers before prefill closes;
    // pair cannot be redispatched. Prefill reads immediately, sleeps 80ms, then drops without replying.
    let prefill_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let prefill_url = format!("http://{}", prefill_listener.local_addr().unwrap());
    let prefill_reqs = Arc::new(Mutex::new(Vec::new()));
    let prefill_reqs_c = Arc::clone(&prefill_reqs);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = prefill_listener.accept().await {
            let prefill_reqs_t = Arc::clone(&prefill_reqs_c);
            tokio::spawn(async move {
                let Some((path, raw_body)) = read_http1_request(&mut socket).await else {
                    return;
                };
                if path == "/abort_request" {
                    let resp = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }
                let parsed: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
                prefill_reqs_t.lock().unwrap().push(parsed);
                tokio::time::sleep(Duration::from_millis(80)).await;
                drop(socket);
            });
        }
    });
    let (decode_url, decode_reqs) = start_immediate_sse_worker(Duration::from_millis(160)).await;
    let ctx_post = build_ctx(
        &[
            ("p", &prefill_url, WorkerMode::Prefill, WireProtocol::Http1),
            ("d", &decode_url, WorkerMode::Decode, WireProtocol::Http1),
        ],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let resp_post = build_router(ctx_post.clone())
        .oneshot(generate_stream_req())
        .await
        .unwrap();
    assert_eq!(resp_post.status(), StatusCode::OK);
    let _ = resp_post.into_body().collect().await;
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert_eq!(
        prefill_reqs.lock().unwrap().len(),
        1,
        "post-2xx prefill close must not redispatch pair"
    );
    assert_eq!(decode_reqs.lock().unwrap().len(), 1);
    let metrics_post = scrape_metrics(&ctx_post).await;
    assert_eq!(retries_count(&metrics_post), 0);

    // With stream_after_prefill = true: router waits for prefill before returning decode's 2xx,
    // so prefill close DOES redispatch a fresh pair.
    let prefill_sap = ScriptedHttp1Worker::start(
        CloseBehavior::CloseAfterRead,
        1,
        CloseBehavior::Ok,
        false,
    )
    .await;
    let (decode_sap_url, decode_sap_reqs) =
        start_immediate_sse_worker(Duration::from_millis(60)).await;
    let ctx_sap = build_ctx(
        &[
            (
                "p",
                &prefill_sap.url,
                WorkerMode::Prefill,
                WireProtocol::Http1,
            ),
            (
                "d",
                &decode_sap_url,
                WorkerMode::Decode,
                WireProtocol::Http1,
            ),
        ],
        1,
        false,
        1,
        Duration::from_secs(2),
        true,
    );
    let resp_sap = build_router(ctx_sap.clone())
        .oneshot(generate_stream_req())
        .await
        .unwrap();
    assert_eq!(resp_sap.status(), StatusCode::OK);
    let _ = resp_sap.into_body().collect().await.unwrap();
    let p_sap = prefill_sap.wait_for_requests(2).await;
    assert_eq!(p_sap.len(), 2);
    assert_ne!(p_sap[0].body["bootstrap_room"], p_sap[1].body["bootstrap_room"]);
    assert_ne!(p_sap[0].body["rid"], p_sap[1].body["rid"]);
    let d_sap = decode_sap_reqs.lock().unwrap().clone();
    assert!(d_sap
        .iter()
        .any(|b| b["bootstrap_room"] == p_sap[1].body["bootstrap_room"]));
    let metrics_sap = scrape_metrics(&ctx_sap).await;
    assert_eq!(retries_count(&metrics_sap), 0);
    assert_eq!(closed_count(&metrics_sap, &prefill_sap.url, "redispatched"), 1);

    pass("pd_generate_stream_post_2xx_boundary");
}

#[tokio::test]
async fn prometheus_counter_format_and_labels() {
    let w_plain =
        ScriptedHttp1Worker::start(CloseBehavior::CloseAfterRead, 1, CloseBehavior::Ok, false)
            .await;
    let ctx_plain = build_ctx(
        &[("w", &w_plain.url, WorkerMode::Plain, WireProtocol::Http1)],
        1,
        false,
        1,
        Duration::from_secs(2),
        false,
    );
    let _ = build_router(ctx_plain.clone())
        .oneshot(chat_req(json!({"stream": false})))
        .await
        .unwrap();
    let text = scrape_metrics(&ctx_plain).await;
    assert!(
        text.contains("# TYPE sgl_router_worker_closed_connections_total counter"),
        "missing counter TYPE header:\n{text}"
    );
    let expected = format!(
        r#"sgl_router_worker_closed_connections_total{{worker_url="{}",action="resent"}} 1"#,
        w_plain.url
    );
    assert!(text.contains(&expected), "missing line `{expected}`:\n{text}");
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("sgl_router_worker_closed_connections_total{") {
            let labels = rest.split('}').next().unwrap_or("");
            assert!(
                labels.contains("worker_url=") && labels.contains("action="),
                "unexpected labels: {line}"
            );
            assert_eq!(labels.matches(',').count(), 1, "unexpected extra label: {line}");
        }
    }

    pass("prometheus_counter_format_and_labels");
}
