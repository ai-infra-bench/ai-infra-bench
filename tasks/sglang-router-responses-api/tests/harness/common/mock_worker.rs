// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Minimal axum mock of an SGLang HTTP worker, adapted from the router's Base
//! `tests/proxy/common/mock_worker.rs` for a router that runs as its own process and finds its
//! workers by introspection: `/server_info` can be set per worker (PD role, OpenAI settings,
//! served model, inline system turns), the partial-body worker answers that lookup before it
//! cuts a reply short, and `stop` closes a registered worker so that a dispatch to it fails to
//! connect.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, MethodRouter};
use axum::Json;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

/// Headers captured from the most recent inbound request.
#[derive(Default)]
pub struct CapturedHeaders {
    pub seen: HashSet<String>,            // names (kept for backwards compat)
    pub headers: HashMap<String, String>, // name -> value (last write wins)
    pub last_body: Option<Bytes>,
}

#[derive(Clone)]
pub struct MockWorkerState {
    pub captured: Arc<Mutex<CapturedHeaders>>,
    pub stream_chunks: Arc<Vec<&'static str>>,
}

/// A running mock SGLang worker. Shuts down on Drop via the oneshot sender.
pub struct MockWorker {
    pub url: String,
    pub captured: Arc<Mutex<CapturedHeaders>>,
    #[allow(dead_code)]
    pub abort_log: Arc<Mutex<Vec<Value>>>,
    server_info: Arc<Mutex<Value>>,
    _shutdown: oneshot::Sender<()>,
}

/// What a scripted worker's chat streams have done so far.
#[derive(Default)]
pub struct StreamLog {
    requests: AtomicUsize,
    sent: AtomicUsize,
    closed: AtomicUsize,
}

impl StreamLog {
    /// Chat requests received.
    pub fn requests(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }

    /// Body bytes the worker's connections have taken from the scripts.
    pub fn sent(&self) -> usize {
        self.sent.load(Ordering::SeqCst)
    }

    /// Streams that are over, because the script ended or the router closed the connection.
    pub fn closed(&self) -> usize {
        self.closed.load(Ordering::SeqCst)
    }
}

/// Counts a stream as closed when its connection drops it.
struct OpenStream(Arc<StreamLog>);

impl Drop for OpenStream {
    fn drop(&mut self) {
        self.0.closed.fetch_add(1, Ordering::SeqCst);
    }
}

fn abort_request_route<S>(log: Arc<Mutex<Vec<Value>>>) -> MethodRouter<S>
where
    S: Clone + Send + Sync + 'static,
{
    post(move |Json(body): Json<Value>| async move {
        log.lock().unwrap().push(body);
        StatusCode::OK
    })
}

/// `/server_info` advertises `served_model_name="tiny"` unless a test sets it otherwise, so the
/// router's introspection registers the worker for the model the tests use.
fn tiny_server_info() -> Arc<Mutex<Value>> {
    Arc::new(Mutex::new(json!({"served_model_name": "tiny"})))
}

fn server_info_route<S>(info: Arc<Mutex<Value>>) -> MethodRouter<S>
where
    S: Clone + Send + Sync + 'static,
{
    get(move || {
        let body = info.lock().unwrap().clone();
        async move { Json(body) }
    })
}

/// Serve `app` on a random port of 127.0.0.1 until the returned sender is dropped.
async fn serve(app: axum::Router) -> (String, oneshot::Sender<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await
            .unwrap();
    });
    (format!("http://{addr}"), tx)
}

impl MockWorker {
    /// Bind to a random port on 127.0.0.1 and start serving.
    ///
    /// `stream_chunks` are the raw SSE bytes returned when a streaming
    /// chat-completion request arrives.
    pub async fn start(stream_chunks: Vec<&'static str>) -> Self {
        let captured = Arc::new(Mutex::new(CapturedHeaders::default()));
        let abort_log: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_info = tiny_server_info();
        let state = MockWorkerState {
            captured: captured.clone(),
            stream_chunks: Arc::new(stream_chunks),
        };
        let app = axum::Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(chat))
            .route("/generate", post(generate))
            .route("/v1/embeddings", post(embeddings))
            .route("/v1/classify", post(classify))
            .route("/v1/rerank", post(rerank))
            .route("/server_info", server_info_route(server_info.clone()))
            .route("/abort_request", abort_request_route(abort_log.clone()))
            .with_state(state);
        let (url, shutdown) = serve(app).await;
        Self {
            url,
            captured,
            abort_log,
            server_info,
            _shutdown: shutdown,
        }
    }

    /// The last request body as JSON, polled because a PD prefill is dispatched in the background.
    pub async fn captured_json(&self) -> Value {
        let start = std::time::Instant::now();
        loop {
            if let Some(body) = self.captured.lock().unwrap().last_body.clone() {
                return serde_json::from_slice(&body).unwrap();
            }
            assert!(start.elapsed() < Duration::from_secs(2), "no body captured");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Start a worker whose chat and `/generate` routes stream `chunks`, waiting `delay` before
    /// each one.
    pub async fn start_slow_stream(chunks: Vec<&'static str>, delay: Duration) -> Self {
        let captured = Arc::new(Mutex::new(CapturedHeaders::default()));
        let abort_log: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_info = tiny_server_info();

        #[derive(Clone)]
        struct SlowState {
            captured: Arc<Mutex<CapturedHeaders>>,
            chunks: Arc<Vec<&'static str>>,
            delay: Duration,
        }

        async fn slow_chat(
            State(s): State<SlowState>,
            headers: HeaderMap,
            body: Bytes,
        ) -> Response<Body> {
            {
                let mut g = s.captured.lock().unwrap();
                g.last_body = Some(body.clone());
                for (k, v) in headers.iter() {
                    g.seen.insert(k.as_str().to_string());
                    if let Ok(val) = v.to_str() {
                        g.headers.insert(k.as_str().to_string(), val.to_string());
                    }
                }
            }
            let delay = s.delay;
            let chunks = s.chunks.as_ref().clone();
            let stream = futures::stream::iter(chunks).then(move |chunk| async move {
                tokio::time::sleep(delay).await;
                Ok::<_, std::io::Error>(Bytes::from(chunk))
            });
            let mut r = Response::new(Body::from_stream(stream));
            *r.status_mut() = StatusCode::OK;
            r.headers_mut().insert(
                HeaderName::from_static("content-type"),
                "text/event-stream".parse().unwrap(),
            );
            r
        }

        let state = SlowState {
            captured: captured.clone(),
            chunks: Arc::new(chunks),
            delay,
        };
        let app = axum::Router::new()
            .route("/v1/chat/completions", post(slow_chat))
            .route("/generate", post(slow_chat))
            .route("/server_info", server_info_route(server_info.clone()))
            .route("/abort_request", abort_request_route(abort_log.clone()))
            .with_state(state);
        let (url, shutdown) = serve(app).await;
        Self {
            url,
            captured,
            abort_log,
            server_info,
            _shutdown: shutdown,
        }
    }

    /// Start a worker whose chat route streams `script(request)`. An `Err` item cuts the
    /// connection, as when the worker dies.
    pub async fn start_scripted<F, S>(script: F) -> (Self, Arc<StreamLog>)
    where
        F: Fn(Value) -> S + Send + Sync + 'static,
        S: Stream<Item = std::io::Result<Bytes>> + Send + 'static,
    {
        let captured = Arc::new(Mutex::new(CapturedHeaders::default()));
        let abort_log: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_info = tiny_server_info();
        let log = Arc::new(StreamLog::default());
        let script = Arc::new(script);
        let (seen, counts) = (captured.clone(), log.clone());
        let scripted = post(move |body: Bytes| {
            let (seen, counts, script) = (seen.clone(), counts.clone(), script.clone());
            async move {
                counts.requests.fetch_add(1, Ordering::SeqCst);
                seen.lock().unwrap().last_body = Some(body.clone());
                let open = OpenStream(counts);
                let stream = script(serde_json::from_slice(&body).unwrap()).map(move |chunk| {
                    if let Ok(bytes) = &chunk {
                        open.0.sent.fetch_add(bytes.len(), Ordering::SeqCst);
                    }
                    chunk
                });
                ([("content-type", "text/event-stream")], Body::from_stream(stream))
            }
        });
        let app = axum::Router::new()
            .route("/v1/chat/completions", scripted)
            .route("/server_info", server_info_route(server_info.clone()))
            .route("/abort_request", abort_request_route(abort_log.clone()));
        let (url, shutdown) = serve(app).await;
        let worker = Self {
            url,
            captured,
            abort_log,
            server_info,
            _shutdown: shutdown,
        };
        (worker, log)
    }

    /// Bind to a random port and start a worker that ALWAYS returns the given
    /// HTTP status code and JSON body with `Content-Type: application/json`.
    /// Used to test router behaviour when the upstream returns an error.
    pub async fn start_returning_error(status: StatusCode, body: Value) -> Self {
        let captured = Arc::new(Mutex::new(CapturedHeaders::default()));
        let abort_log: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_info = tiny_server_info();
        let body_arc = Arc::new(body.to_string());

        #[derive(Clone)]
        struct ErrorState {
            captured: Arc<Mutex<CapturedHeaders>>,
            body_str: Arc<String>,
            status: StatusCode,
        }

        async fn error_handler(
            State(s): State<ErrorState>,
            headers: HeaderMap,
            body: Bytes,
        ) -> Response<Body> {
            {
                let mut g = s.captured.lock().unwrap();
                g.last_body = Some(body);
                for (k, v) in headers.iter() {
                    g.seen.insert(k.as_str().to_string());
                    if let Ok(val) = v.to_str() {
                        g.headers.insert(k.as_str().to_string(), val.to_string());
                    }
                }
            }
            let mut r = Response::new(Body::from(s.body_str.as_ref().clone()));
            *r.status_mut() = s.status;
            r.headers_mut().insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("application/json"),
            );
            r
        }

        let state = ErrorState {
            captured: captured.clone(),
            body_str: body_arc,
            status,
        };
        let app = axum::Router::new()
            .route("/v1/chat/completions", post(error_handler))
            .route("/generate", post(error_handler))
            .route("/server_info", server_info_route(server_info.clone()))
            .route("/abort_request", abort_request_route(abort_log.clone()))
            .with_state(state);
        let (url, shutdown) = serve(app).await;
        Self {
            url,
            captured,
            abort_log,
            server_info,
            _shutdown: shutdown,
        }
    }

    /// Start a worker that answers a POST with `status` and a `Content-Length` larger than the
    /// `partial_body_bytes` it then writes before closing the connection, so the router sees a
    /// reply that the upstream cut off mid-body. Raw TCP gives the frame-level control that axum
    /// does not; the router's `/server_info` and `/model_info` lookups are answered first, like
    /// the axum-based variants do.
    pub async fn start_returning_partial_body(
        status: StatusCode,
        partial_body_bytes: &'static [u8],
    ) -> Self {
        let captured = Arc::new(Mutex::new(CapturedHeaders::default()));
        let abort_log: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_info = tiny_server_info();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        let url = format!("http://{addr}");
        let (tx, mut rx) = oneshot::channel::<()>();
        let info = server_info.clone();
        tokio::spawn(async move {
            loop {
                let sock = tokio::select! {
                    _ = &mut rx => return,
                    accept = listener.accept() => match accept {
                        Ok((sock, _)) => sock,
                        Err(_) => return,
                    },
                };
                tokio::spawn(answer_partially(sock, status, partial_body_bytes, info.clone()));
            }
        });
        Self {
            url,
            captured,
            abort_log,
            server_info,
            _shutdown: tx,
        }
    }

    /// Replace what this worker's `/server_info` reports. Set it before the router starts:
    /// the router reads it once, when it registers the worker.
    pub fn set_server_info(&self, info: Value) {
        *self.server_info.lock().unwrap() = info;
    }

    /// Stop listening, so a dispatch to this worker fails to connect.
    pub async fn stop(self) {
        let addr = self.url.trim_start_matches("http://").to_owned();
        drop(self);
        for _ in 0..500 {
            if TcpStream::connect(&addr).await.is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{addr} still accepts connections after its worker stopped");
    }
}

/// One connection of `start_returning_partial_body`.
async fn answer_partially(
    mut sock: TcpStream,
    status: StatusCode,
    partial_body_bytes: &'static [u8],
    server_info: Arc<Mutex<Value>>,
) {
    // Drain the request bytes until we see end-of-headers (`\r\n\r\n`). We
    // deliberately do NOT fully consume a request body — the router has
    // already sent it before awaiting our response, and we want to write the
    // truncated response promptly.
    let mut buf = [0u8; 4096];
    let mut acc: Vec<u8> = Vec::new();
    while !acc.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = match sock.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        acc.extend_from_slice(&buf[..n]);
        if acc.len() > 64 * 1024 {
            // Defensive: don't loop forever if the request never produces a
            // header terminator.
            break;
        }
    }
    if acc.starts_with(b"GET ") {
        let (head, body) = if acc.starts_with(b"GET /server_info ") {
            ("200 OK", server_info.lock().unwrap().to_string())
        } else {
            ("404 Not Found", String::new())
        };
        let reply = format!(
            "HTTP/1.1 {head}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = sock.write_all(reply.as_bytes()).await;
        let _ = sock.flush().await;
        return;
    }
    // Write a response with a Content-Length larger than the bytes we will
    // actually write, then drop the socket before the body completes.
    let declared_len = partial_body_bytes.len() + 1024;
    let head = format!(
        "HTTP/1.1 {status_u16} {phrase}\r\n\
         content-type: application/json\r\n\
         content-length: {declared_len}\r\n\
         connection: close\r\n\
         \r\n",
        status_u16 = status.as_u16(),
        phrase = status.canonical_reason().unwrap_or("OK"),
    );
    if sock.write_all(head.as_bytes()).await.is_err() {
        return;
    }
    if sock.write_all(partial_body_bytes).await.is_err() {
        return;
    }
    // Flush, then drop — the client should see content-length mismatch as a
    // transport-level body read failure.
    let _ = sock.flush().await;
}

fn capture_request(s: &MockWorkerState, headers: &HeaderMap, body: &Bytes) -> Value {
    let mut g = s.captured.lock().unwrap();
    g.last_body = Some(body.clone());
    for (k, v) in headers.iter() {
        g.seen.insert(k.as_str().to_string());
        if let Ok(val) = v.to_str() {
            g.headers.insert(k.as_str().to_string(), val.to_string());
        }
    }
    serde_json::from_slice(body).unwrap_or(Value::Null)
}

/// `Some` SSE response of `stream_chunks` when the request asked to stream.
fn stream_response(s: &MockWorkerState, request: &Value) -> Option<Response<Body>> {
    if request.get("stream").and_then(|x| x.as_bool()) != Some(true) {
        return None;
    }
    let chunks: Vec<_> = s
        .stream_chunks
        .iter()
        .map(|c| Ok::<_, std::io::Error>(Bytes::from(*c)))
        .collect();
    let body = Body::from_stream(futures::stream::iter(chunks));
    let mut r = Response::new(body);
    *r.status_mut() = StatusCode::OK;
    r.headers_mut().insert(
        HeaderName::from_static("content-type"),
        "text/event-stream".parse().unwrap(),
    );
    Some(r)
}

async fn chat(State(s): State<MockWorkerState>, headers: HeaderMap, body: Bytes) -> Response<Body> {
    let v = capture_request(&s, &headers, &body);
    if let Some(r) = stream_response(&s, &v) {
        return r;
    }
    let resp = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": v["model"].as_str().unwrap_or("unknown"),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    });
    Json(resp).into_response()
}

/// SGLang's native `/generate` response shape, echoing the request's `rid`.
async fn generate(
    State(s): State<MockWorkerState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let v = capture_request(&s, &headers, &body);
    if let Some(r) = stream_response(&s, &v) {
        return r;
    }
    Json(serde_json::json!({
        "text": "ok",
        "output_ids": [1, 2],
        "meta_info": {"id": v["rid"], "finish_reason": {"type": "stop"}},
    }))
    .into_response()
}

/// An OpenAI embeddings response.
async fn embeddings(
    State(s): State<MockWorkerState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    capture_request(&s, &headers, &body);
    let data = [serde_json::json!({"object": "embedding", "embedding": [0.5], "index": 0})];
    Json(serde_json::json!({"object": "list", "data": data, "model": "tiny"})).into_response()
}

/// A classify response for one prompt.
async fn classify(
    State(s): State<MockWorkerState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    capture_request(&s, &headers, &body);
    let data =
        [serde_json::json!({"index": 0, "label": "LABEL_0", "probs": [1.0], "num_classes": 1})];
    Json(serde_json::json!({"object": "list", "data": data, "model": "tiny"})).into_response()
}

/// A rerank response, a list of scored documents.
async fn rerank(
    State(s): State<MockWorkerState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    capture_request(&s, &headers, &body);
    Json(serde_json::json!([{"score": 0.5, "index": 0}])).into_response()
}
