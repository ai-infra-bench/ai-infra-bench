// Hidden parity tests for POST /v1/responses: the router must give a client what the engine's
// own /v1/responses gives for the same request and model output.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use sgl_router::config::{Cli, Config};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::mock_worker::MockWorker;
use crate::common::streaming::collect_body;

const MODEL: &str = "tiny";

fn config() -> Config {
    <Cli as clap::Parser>::parse_from([
        "sgl-router",
        "--model-id",
        MODEL,
        "--tokenizer-path",
        "tests/fixtures/tiny_tokenizer.json",
        "--worker-urls",
        "http://placeholder:0",
    ])
    .into_config()
    .expect("flags must parse")
}

fn build_ctx(url: String) -> Arc<AppContext> {
    let cfg = config();
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId(url.clone()),
        url,
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId(MODEL.into())],
        ..Default::default()
    });
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

async fn send(
    ctx: Arc<AppContext>,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, String, Vec<u8>) {
    let mut b = Request::builder().method(method).uri(path);
    let body = match body {
        Some(v) => {
            b = b.header("content-type", "application/json");
            Body::from(serde_json::to_vec(&v).unwrap())
        }
        None => Body::empty(),
    };
    let res = build_router(ctx).oneshot(b.body(body).unwrap()).await.unwrap();
    let status = res.status();
    let ct = res
        .headers()
        .get("content-type")
        .map(|v| v.to_str().unwrap().to_owned())
        .unwrap_or_default();
    (status, ct, collect_body(res.into_body()).await.to_vec())
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn chunk(delta: Value, finish: Option<&str>) -> &'static str {
    let c = json!({"id": "c", "object": "chat.completion.chunk",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    leak(format!("data: {c}\n\n"))
}

fn usage_chunk(p: u64, c: u64) -> &'static str {
    let u = json!({"id": "c", "object": "chat.completion.chunk", "choices": [],
                   "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}});
    leak(format!("data: {u}\n\n"))
}

const DONE: &str = "data: [DONE]\n\n";

fn tool_delta(index: u64, id_name: Option<(&str, &str)>, args: &str) -> Value {
    let mut call = json!({"index": index, "type": "function", "function": {"arguments": args}});
    if let Some((id, name)) = id_name {
        call["id"] = json!(id);
        call["function"]["name"] = json!(name);
    }
    json!({ "tool_calls": [call] })
}

fn events(body: &[u8]) -> Vec<(String, Value)> {
    let text = String::from_utf8_lossy(body);
    text.split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .map(|b| {
            let mut ev = String::new();
            let mut data = Value::Null;
            for line in b.lines() {
                if let Some(e) = line.strip_prefix("event: ") {
                    ev = e.to_owned();
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data = serde_json::from_str(d).unwrap_or(Value::String(d.to_owned()));
                }
            }
            (ev, data)
        })
        .collect()
}

fn sent(mock: &MockWorker) -> Value {
    mock.captured
        .lock()
        .unwrap()
        .last_body
        .clone()
        .map(|b| serde_json::from_slice(&b).unwrap_or(Value::Null))
        .unwrap_or(Value::Null)
}

fn chat_reply(message: Value, finish: Value, usage: Value) -> Value {
    json!({"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": MODEL,
           "choices": [{"index": 0, "message": message, "finish_reason": finish}],
           "usage": usage})
}



fn weather_tool() -> Value {
    json!({"type": "function", "name": "get_weather", "description": "Get weather",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                          "required": ["city"]},
           "strict": true})
}

fn chat_weather_tool() -> Value {
    json!({"type": "function", "function": {"name": "get_weather", "description": "Get weather",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                          "required": ["city"]},
           "strict": true}})
}

/// Sends a Responses request to a default mock worker and returns (status, body, chat request).
async fn convert(req: Value) -> (StatusCode, Value, Value) {
    let mock = MockWorker::start(vec![]).await;
    let (st, _, body) = send(build_ctx(mock.url.clone()), "POST", "/v1/responses", Some(req)).await;
    let body = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
    (st, body, sent(&mock))
}

/// Serves `reply` as the engine's buffered chat completion and returns the Responses body.
async fn buffered(req: Value, reply: Value) -> (StatusCode, Value) {
    let mock = MockWorker::start_returning_error(StatusCode::OK, reply).await;
    let (st, _, body) = send(build_ctx(mock.url.clone()), "POST", "/v1/responses", Some(req)).await;
    (st, serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null))
}

/// Streams `chunks` as the engine's chat SSE reply; returns the events and the chat request.
async fn streamed(req: Value, chunks: Vec<&'static str>) -> (Vec<(String, Value)>, Value) {
    let mock = MockWorker::start(chunks).await;
    let (st, ct, body) = send(build_ctx(mock.url.clone()), "POST", "/v1/responses", Some(req)).await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(ct.starts_with("text/event-stream"), "{ct}");
    let text = String::from_utf8_lossy(&body).into_owned();
    assert!(!text.contains("[DONE]"), "the chat terminator must not leak: {text}");
    let evs = events(&body);
    assert!(!evs.is_empty());
    for (i, (ev, data)) in evs.iter().enumerate() {
        assert_eq!(data["type"], ev.as_str(), "event {i} name and type differ");
        assert_eq!(data["sequence_number"], i as u64, "event {i} sequence_number");
    }
    assert_eq!(evs[0].0, "response.created");
    assert_eq!(evs[1].0, "response.in_progress");
    (evs, sent(&mock))
}

fn final_response(evs: &[(String, Value)]) -> &Value {
    &evs.last().unwrap().1["response"]
}

fn item_id_of(ev: &str, data: &Value) -> String {
    if ev == "response.output_item.added" || ev == "response.output_item.done" {
        data["item"]["id"].as_str().unwrap_or_default().to_owned()
    } else {
        data["item_id"].as_str().unwrap_or_default().to_owned()
    }
}

/// The event names of one output item, in stream order.
fn item_events(evs: &[(String, Value)], id: &str) -> Vec<String> {
    evs.iter()
        .filter(|(e, d)| e.starts_with("response.") && !e.starts_with("response.created")
                && item_id_of(e, d) == id)
        .map(|(e, _)| e.clone())
        .collect()
}

/// Every streamed item opens and closes once, its events carry its final `output_index`,
/// and the terminal response lists exactly the streamed items.
fn assert_item_framing(evs: &[(String, Value)]) {
    let output = final_response(evs)["output"].as_array().unwrap().clone();
    let added: Vec<&Value> = evs.iter().filter(|(e, _)| e == "response.output_item.added")
        .map(|(_, d)| d).collect();
    assert_eq!(added.len(), output.len(), "one output_item.added per output item");
    for (pos, item) in output.iter().enumerate() {
        let id = item["id"].as_str().unwrap();
        let names = item_events(evs, id);
        assert_eq!(names.first().map(String::as_str), Some("response.output_item.added"), "{id}: {names:?}");
        assert_eq!(names.last().map(String::as_str), Some("response.output_item.done"), "{id}: {names:?}");
        for (e, d) in evs.iter().filter(|(e, d)| item_id_of(e, d) == id) {
            assert_eq!(d["output_index"], pos as u64, "{e} of {id} has the wrong output_index");
        }
    }
}

fn find_item<'a>(output: &'a Value, pred: impl Fn(&Value) -> bool) -> &'a Value {
    output.as_array().unwrap().iter().find(|i| pred(i)).unwrap_or_else(|| panic!("no such item in {output}"))
}

/// A function call found by its name and, when given, its arguments. Call ids are the
/// router's to mint, so they only need to be present and distinct.
fn call_item<'a>(output: &'a Value, name: &str, args: Option<&str>) -> &'a Value {
    let calls: Vec<&Value> = output.as_array().unwrap().iter()
        .filter(|i| i["type"] == "function_call").collect();
    let ids: std::collections::HashSet<&str> = calls.iter()
        .map(|c| c["call_id"].as_str().filter(|s| !s.is_empty()).expect("call_id")).collect();
    assert_eq!(ids.len(), calls.len(), "call ids must be distinct: {output}");
    find_item(output, |i| i["type"] == "function_call" && i["name"] == name
              && args.map_or(true, |a| i["arguments"] == a))
}

fn message_item(output: &Value) -> &Value {
    find_item(output, |i| i["type"] == "message")
}

/// Chat messages compared the way a chat template sees them: a content list of text
/// parts equals the joined string, and a null field (or empty content) equals an absent one.
/// Drops null-valued object keys, which the engine treats as absent.
pub(crate) fn strip_nulls(v: &Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(
            m.iter().filter(|(_, x)| !x.is_null()).map(|(k, x)| (k.clone(), strip_nulls(x))).collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(strip_nulls).collect()),
        _ => v.clone(),
    }
}

pub(crate) fn norm_messages(messages: &Value) -> Value {
    let norm = |m: &Value| -> Value {
        let mut out = serde_json::Map::new();
        for (k, v) in m.as_object().unwrap() {
            if v.is_null() || (k == "content" && v == "") {
                continue;
            }
            if k == "content" {
                if let Some(parts) = v.as_array() {
                    if !parts.is_empty() && parts.iter().all(|p| p["type"] == "text") {
                        let s: String = parts.iter().map(|p| p["text"].as_str().unwrap_or("")).collect();
                        out.insert(k.clone(), Value::String(s));
                        continue;
                    }
                }
            }
            out.insert(k.clone(), v.clone());
        }
        Value::Object(out)
    };
    Value::Array(messages.as_array().unwrap().iter().map(norm).collect())
}

fn max_tokens(chat: &Value) -> Value {
    chat.get("max_completion_tokens").or_else(|| chat.get("max_tokens")).cloned().unwrap_or(Value::Null)
}

// ---------------------------------------------------------------- request conversion

#[tokio::test]
async fn request_messages_follow_the_engine() {
    let (st, _, chat) = convert(json!({"model": MODEL, "instructions": "sys", "input": [
        {"type": "message", "role": "developer", "content": "dev note"},
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "hi"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "prev"}]},
        {"role": "user", "content": "again"}]})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "system", "content": "sys\n\nDeveloper instructions:\ndev note"},
        {"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "auto"}}]},
        {"role": "assistant", "content": "prev"},
        {"role": "user", "content": "again"}])));
    for k in ["input", "instructions"] {
        assert!(chat.get(k).is_none(), "`{k}` must not reach the chat route: {chat}");
    }
}

#[tokio::test]
async fn request_replays_function_calls_like_the_engine() {
    let (st, _, chat) = convert(json!({"model": MODEL, "tools": [weather_tool()], "tool_choice": "auto",
        "input": [
            {"role": "user", "content": "weather?"},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"bj\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
            {"type": "function_call", "call_id": "c2", "name": "get_weather", "arguments": "{\"city\":"},
            {"type": "function_call_output", "call_id": "c2", "output": "rainy"},
            {"role": "user", "content": "thanks"}]})).await;
    assert_eq!(st, StatusCode::OK);
    let call = |id: &str, args: &str| json!({"role": "assistant", "content": null, "tool_calls": [
        {"id": id, "type": "function", "function": {"name": "get_weather", "arguments": args}}]});
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "user", "content": "weather?"},
        call("c1", "{\"city\":\"bj\"}"),
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        call("c2", "{}"),
        {"role": "tool", "tool_call_id": "c2", "content": "rainy"},
        {"role": "user", "content": "thanks"}])));
    assert_eq!(strip_nulls(&chat["tools"]), json!([chat_weather_tool()]));
    assert!(chat.get("tool_choice").is_none() || chat["tool_choice"] == "auto", "{chat}");
}

#[tokio::test]
async fn replayed_arguments_that_are_not_a_json_object_become_empty() {
    for (args, want) in [
        (json!("{\"city\":\"bj\"}"), "{\"city\":\"bj\"}"),
        (json!({"city": "bj"}), "{\"city\":\"bj\"}"),
        (json!("{\"city\":"), "{}"),
        (json!("[1]"), "{}"),
        (json!(""), "{}"),
        (json!(5), "{}"),
        (Value::Null, "{}"),
    ] {
        let (st, _, chat) = convert(json!({"model": MODEL, "input": [
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": args.clone()},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"}]})).await;
        assert_eq!(st, StatusCode::OK, "{args}");
        let got = chat["messages"][0]["tool_calls"][0]["function"]["arguments"].as_str().unwrap().to_owned();
        let got: Value = serde_json::from_str(&got).unwrap();
        assert_eq!(got, serde_json::from_str::<Value>(want).unwrap(), "{args}");
    }
}

#[tokio::test]
async fn request_merges_replayed_reasoning_into_the_assistant_turn() {
    let (st, _, chat) = convert(json!({"model": MODEL, "input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "plan"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "next"}]})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "answer", "reasoning_content": "plan"},
        {"role": "user", "content": "next"}])));
}

#[tokio::test]
async fn request_converts_every_tool_choice_form() {
    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": [weather_tool()],
                                      "tool_choice": "required"})).await;
    assert_eq!(chat["tool_choice"], "required");
    assert_eq!(strip_nulls(&chat["tools"]), json!([chat_weather_tool()]));

    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": [weather_tool()],
        "tool_choice": {"type": "function", "name": "get_weather"}})).await;
    assert_eq!(strip_nulls(&chat["tool_choice"]), json!({"type": "function", "function": {"name": "get_weather"}}));


    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": [weather_tool()],
        "tool_choice": "none", "parallel_tool_calls": false})).await;
    assert_eq!(chat["tool_choice"], "none");
    assert_eq!(chat["parallel_tool_calls"], false);
}

#[tokio::test]
async fn request_converts_text_format() {
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x", "text": {"format": {
        "type": "json_schema", "name": "out", "schema": schema.clone(), "strict": true}}})).await;
    // `strict: true` and an omitted `strict` constrain the engine the same way.
    let mut format = strip_nulls(&chat["response_format"]);
    if let Some(js) = format.get_mut("json_schema").and_then(Value::as_object_mut) {
        if js.get("strict") == Some(&json!(true)) {
            js.remove("strict");
        }
    }
    assert_eq!(format, json!({"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}));
    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x",
        "text": {"format": {"type": "json_object"}}})).await;
    assert_eq!(strip_nulls(&chat["response_format"]), json!({"type": "json_object"}));
}

#[tokio::test]
async fn request_maps_sampling_options_and_passes_sglang_extensions() {
    let (st, body, chat) = convert(json!({"model": MODEL, "input": "x", "temperature": 0.2, "top_p": 0.9,
        "top_k": 5, "max_output_tokens": 64, "reasoning": {"effort": "low"},
        "chat_template_kwargs": {"enable_thinking": true}, "metadata": {"k": "v"},
        "store": false, "truncation": "disabled"})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(chat["temperature"], 0.2);
    assert_eq!(chat["top_p"], 0.9);
    assert_eq!(chat["top_k"], 5);
    assert_eq!(chat["chat_template_kwargs"], json!({"enable_thinking": true}));
    assert_eq!(max_tokens(&chat), 64);
    assert_eq!(chat["reasoning_effort"], "low");
    assert_eq!(body["max_output_tokens"], 64);
    assert_eq!(body["temperature"], 0.2);
}

#[tokio::test]
async fn stateless_and_unsupported_requests_are_refused_before_any_worker() {
    for req in [
        json!({"model": MODEL, "input": "x", "previous_response_id": "resp_1"}),
        json!({"model": MODEL, "input": "x", "conversation": {"id": "conv_1"}}),
        json!({"model": MODEL, "input": "x", "background": true}),
        json!({"model": MODEL, "input": [{"type": "item_reference", "id": "msg_1"}]}),
        json!({"model": MODEL, "input": "x", "top_logprobs": 3}),
        json!({"model": MODEL, "input": "x", "include": ["bogus.value"]}),
        json!({"model": MODEL, "input": "x", "include": ["message.output_text.logprobs"]}),
        json!({"model": MODEL, "prompt": {"id": "pmpt_1"}}),
        json!({"model": MODEL, "input": []}),
    ] {
        let (st, body, chat) = convert(req.clone()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{req}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{req}: {body}");
        assert!(!body["error"]["message"].as_str().unwrap_or_default().is_empty(), "{req}");
        assert!(chat.is_null(), "{req} must not reach a worker");
    }
    let (st, body, _) = convert(json!({"model": MODEL, "input": "x",
        "include": ["reasoning.encrypted_content"], "store": false})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn stored_response_routes_are_unsupported() {
    for (method, path) in [("GET", "/v1/responses/resp_1"), ("DELETE", "/v1/responses/resp_1"),
                           ("GET", "/v1/responses/resp_1/input_items"),
                           ("POST", "/v1/responses/resp_1/cancel")] {
        let mock = MockWorker::start(vec![]).await;
        let (st, _, body) = send(build_ctx(mock.url.clone()), method, path, None).await;
        assert_eq!(st, StatusCode::NOT_IMPLEMENTED, "{method} {path}");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["error"].is_object(), "{method} {path}: {v}");
        assert!(sent(&mock).is_null());
    }
}

#[tokio::test]
async fn engine_errors_keep_the_openai_envelope() {
    let mock = MockWorker::start_returning_error(StatusCode::BAD_REQUEST, json!({"object": "error",
        "message": "bad schema", "type": "BadRequestError", "param": "text", "code": 400})).await;
    let (st, _, b) = send(build_ctx(mock.url.clone()), "POST", "/v1/responses",
                          Some(json!({"model": MODEL, "input": "x"}))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["error"]["message"], "bad schema");
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "text");
    assert_eq!(v["error"]["code"], 400);

    let mock = MockWorker::start_returning_error(StatusCode::INTERNAL_SERVER_ERROR, json!({"object": "error",
        "message": "CUDA error: secret path /x", "type": "InternalServerError", "code": 500})).await;
    let (st, _, b) = send(build_ctx(mock.url.clone()), "POST", "/v1/responses",
                          Some(json!({"model": MODEL, "input": "x"}))).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    let v: Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["error"]["type"], "server_error");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(!msg.is_empty() && !msg.contains("CUDA") && !msg.contains("secret"), "{msg}");
}

// ---------------------------------------------------------------- buffered replies

fn usage() -> Value {
    json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
           "prompt_tokens_details": {"cached_tokens": 4},
           "completion_tokens_details": {"reasoning_tokens": 2}})
}

fn tool_call(id: &str, name: &str, args: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})
}

#[tokio::test]
async fn buffered_reasoning_with_summary_and_usage() {
    let (st, r) = buffered(json!({"model": MODEL, "input": "x", "reasoning": {"summary": "auto"}}),
        chat_reply(json!({"role": "assistant", "reasoning_content": "think", "content": "done"}),
                   json!("stop"), usage())).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(r["object"], "response");
    assert!(r["id"].as_str().is_some_and(|s| !s.is_empty()), "{r}");
    assert_eq!(r["status"], "completed");
    let out = r["output"].as_array().unwrap();
    assert_eq!(out.len(), 2, "{r}");
    assert_eq!(out[0]["type"], "reasoning");
    assert_eq!(out[0]["summary"], json!([{"type": "summary_text", "text": "think"}]));
    assert_eq!(out[0]["content"], json!([{"type": "reasoning_text", "text": "think"}]));
    assert_eq!(out[1]["type"], "message");
    assert_eq!(out[1]["content"][0]["type"], "output_text");
    assert_eq!(out[1]["content"][0]["text"], "done");
    assert_eq!(r["usage"]["input_tokens"], 10);
    assert_eq!(r["usage"]["output_tokens"], 5);
    assert_eq!(r["usage"]["total_tokens"], 15);
    assert_eq!(r["usage"]["input_tokens_details"]["cached_tokens"], 4);
    assert_eq!(r["usage"]["output_tokens_details"]["reasoning_tokens"], 2);
}

#[tokio::test]
async fn buffered_reasoning_without_summary() {
    let (_, r) = buffered(json!({"model": MODEL, "input": "x"}),
        chat_reply(json!({"role": "assistant", "reasoning_content": "think", "content": "done"}),
                   json!("stop"), usage())).await;
    let out = r["output"].as_array().unwrap();
    assert_eq!(out[0]["type"], "reasoning");
    assert_eq!(out[0]["summary"], json!([]));
    assert_eq!(out[0]["content"], json!([{"type": "reasoning_text", "text": "think"}]));
}

#[tokio::test]
async fn buffered_text_with_usage() {
    let (_, r) = buffered(json!({"model": MODEL, "input": "x"}),
        chat_reply(json!({"role": "assistant", "content": "done"}), json!("stop"), usage())).await;
    assert_eq!(message_item(&r["output"])["content"][0]["text"], "done");
    assert_eq!(r["usage"]["output_tokens"], 6);
}

#[tokio::test]
async fn buffered_tool_calls() {
    let (_, r) = buffered(json!({"model": MODEL, "input": "x"}),
        chat_reply(json!({"role": "assistant", "content": "let me check",
                          "tool_calls": [tool_call("call_a", "get_weather", "{\"city\":\"bj\"}"),
                                         tool_call("call_b", "get_weather", "{\"city\":\"sh\"}")]}),
                   json!("tool_calls"), usage())).await;
    assert_eq!(r["status"], "completed");
    let out = &r["output"];
    assert_eq!(out.as_array().unwrap().len(), 3, "{r}");
    assert_eq!(message_item(out)["content"][0]["text"], "let me check");
    for args in ["{\"city\":\"bj\"}", "{\"city\":\"sh\"}"] {
        let c = call_item(out, "get_weather", Some(args));
        assert_eq!(c["status"], "completed");
    }
}

#[tokio::test]
async fn buffered_cut_off_is_incomplete() {
    let (_, r) = buffered(json!({"model": MODEL, "input": "x", "max_output_tokens": 8}),
        chat_reply(json!({"role": "assistant", "reasoning_content": "think", "content": "text"}),
                   json!("length"), usage())).await;
    assert_eq!(r["status"], "incomplete", "{r}");
    assert_eq!(r["incomplete_details"]["reason"], "max_output_tokens");
    let out = &r["output"];
    assert_eq!(find_item(out, |i| i["type"] == "reasoning")["status"], "completed");
    let msg = message_item(out)["status"].clone();
    assert!(msg == "completed" || msg == "incomplete", "{msg}");
}

#[tokio::test]
async fn buffered_engine_abort_fails_the_response() {
    let (_, r) = buffered(json!({"model": MODEL, "input": "x"}),
        chat_reply(json!({"role": "assistant", "content": "partial"}), json!("abort"), usage())).await;
    assert_eq!(r["status"], "failed", "{r}");
    assert!(r["error"].is_object(), "{r}");
}

// ---------------------------------------------------------------- streamed replies

#[tokio::test]
async fn stream_text_events() {
    let (evs, chat) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), vec![
        chunk(json!({"role": "assistant", "content": ""}), None),
        chunk(json!({"content": "Hel"}), None), chunk(json!({"content": "lo"}), Some("stop")),
        usage_chunk(3, 2), DONE]).await;
    let names: Vec<&str> = evs.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(names, ["response.created", "response.in_progress", "response.output_item.added",
        "response.content_part.added", "response.output_text.delta", "response.output_text.delta",
        "response.output_text.done", "response.content_part.done", "response.output_item.done",
        "response.completed"]);
    assert_item_framing(&evs);
    let r = final_response(&evs);
    assert_eq!(r["status"], "completed");
    assert_eq!(r["output"][0]["content"][0]["text"], "Hello");
    assert_eq!(r["usage"]["total_tokens"], 5);
    assert_eq!(chat["stream_options"]["include_usage"], true);
    assert_eq!(chat["stream"], true);
}

#[tokio::test]
async fn stream_reasoning_text_events() {
    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), vec![
        chunk(json!({"reasoning_content": "th"}), None), chunk(json!({"reasoning_content": "ink"}), None),
        chunk(json!({"content": "ok"}), Some("stop")), usage_chunk(3, 3), DONE]).await;
    assert_item_framing(&evs);
    let r = final_response(&evs);
    let rs = r["output"][0]["id"].as_str().unwrap().to_owned();
    assert_eq!(item_events(&evs, &rs), ["response.output_item.added", "response.content_part.added",
        "response.reasoning_text.delta", "response.reasoning_text.delta", "response.reasoning_text.done",
        "response.content_part.done", "response.output_item.done"]);
    let deltas: String = evs.iter().filter(|(e, _)| e == "response.reasoning_text.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap()).collect();
    assert_eq!(deltas, "think");
    assert_eq!(r["output"][0]["content"], json!([{"type": "reasoning_text", "text": "think"}]));
    assert_eq!(r["output"][1]["content"][0]["text"], "ok");
}

#[tokio::test]
async fn stream_reasoning_summary_events() {
    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true,
                                   "reasoning": {"summary": "auto"}}), vec![
        chunk(json!({"reasoning_content": "th"}), None), chunk(json!({"reasoning_content": "ink"}), None),
        chunk(json!({"content": "ok"}), Some("stop")), usage_chunk(3, 3), DONE]).await;
    assert_item_framing(&evs);
    let r = final_response(&evs);
    let rs = r["output"][0]["id"].as_str().unwrap().to_owned();
    assert_eq!(item_events(&evs, &rs), ["response.output_item.added",
        "response.reasoning_summary_part.added", "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.delta", "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done", "response.output_item.done"]);
    for (e, d) in evs.iter().filter(|(e, d)| item_id_of(e, d) == rs && e.contains("summary")) {
        assert_eq!(d["summary_index"], 0, "{e}");
        assert!(d.get("content_index").is_none(), "{e}");
    }
    let part_done = evs.iter().find(|(e, _)| e == "response.reasoning_summary_part.done").unwrap();
    assert_eq!(part_done.1["part"], json!({"type": "summary_text", "text": "think"}));
    assert_eq!(r["output"][0]["summary"], json!([{"type": "summary_text", "text": "think"}]));
}

#[tokio::test]
async fn stream_tool_call_events() {
    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), vec![
        chunk(json!({"content": "checking"}), None),
        chunk(tool_delta(0, Some(("call_a", "get_weather")), ""), None),
        chunk(tool_delta(0, None, "{\"city\":"), None), chunk(tool_delta(0, None, "\"bj\"}"), None),
        chunk(tool_delta(1, Some(("call_b", "get_weather")), "{\"city\":\"sh\"}"), Some("tool_calls")),
        usage_chunk(3, 9), DONE]).await;
    assert_item_framing(&evs);
    assert_eq!(evs.last().unwrap().0, "response.completed");
    let r = final_response(&evs);
    for args in ["{\"city\":\"bj\"}", "{\"city\":\"sh\"}"] {
        let item = call_item(&r["output"], "get_weather", Some(args));
        assert_eq!(item["status"], "completed");
        let id = item["id"].as_str().unwrap().to_owned();
        let added = evs.iter().find(|(e, d)| e == "response.output_item.added" && item_id_of(e, d) == id).unwrap();
        assert_eq!(added.1["item"]["call_id"], item["call_id"], "call_id must not change mid-stream");
        assert_eq!(added.1["item"]["name"], "get_weather");
        let names = item_events(&evs, &id);
        assert_eq!(names.first().unwrap(), "response.output_item.added");
        assert!(names.iter().all(|n| n.starts_with("response.output_item.")
                 || n.starts_with("response.function_call_arguments.")), "{names:?}");
        assert_eq!(names[names.len() - 2], "response.function_call_arguments.done");
        let deltas: String = evs.iter()
            .filter(|(e, d)| e == "response.function_call_arguments.delta" && item_id_of(e, d) == id)
            .map(|(_, d)| d["delta"].as_str().unwrap()).collect();
        assert_eq!(deltas, args);
        let done = evs.iter().find(|(e, d)| e == "response.function_call_arguments.done" && item_id_of(e, d) == id).unwrap();
        assert_eq!(done.1["arguments"], args);
    }
    assert_eq!(message_item(&r["output"])["content"][0]["text"], "checking");
}

#[tokio::test]
async fn stream_cut_off_marks_the_truncated_call() {
    let status = |r: &Value, pick: &dyn Fn(&Value) -> bool| find_item(&r["output"], |i| pick(i))["status"].clone();
    let is_call = |name: &'static str| move |i: &Value| i["type"] == "function_call" && i["name"] == name;
    let is_msg = |i: &Value| i["type"] == "message";

    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), vec![
        chunk(tool_delta(0, Some(("call_a", "f")), "{}"), None),
        chunk(json!({"content": "after the call"}), Some("length")), usage_chunk(3, 9), DONE]).await;
    assert_eq!(evs.last().unwrap().0, "response.incomplete");
    let r = final_response(&evs);
    assert_eq!(r["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(status(r, &is_call("f")), "completed");
    let msg = status(r, &is_msg);
    assert!(msg == "completed" || msg == "incomplete", "{msg}");
    assert_item_framing(&evs);

    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), vec![
        chunk(tool_delta(0, Some(("call_a", "f")), "{}"), None),
        chunk(json!({"content": "between"}), None),
        chunk(tool_delta(1, Some(("call_b", "g")), "{\"y\":"), Some("length")), usage_chunk(3, 9), DONE]).await;
    let r = final_response(&evs);
    assert_eq!(evs.last().unwrap().0, "response.incomplete");
    assert_eq!(status(r, &is_call("f")), "completed");
    // The engine marks a call cut off mid-arguments `incomplete` only on the gpt-oss (harmony) path
    // or when its tool parser tracks unfinished calls (`incomplete_tool_call_indices`, only Kimi-K3's
    // at Base); with every other parser the call closes `completed`. The router cannot tell which.
    let truncated = status(r, &is_call("g"));
    assert!(truncated == "completed" || truncated == "incomplete", "{truncated}");
    assert_eq!(status(r, &is_msg), "completed");
    assert_item_framing(&evs);
}

#[tokio::test]
async fn stream_that_ends_early_or_aborts_fails() {
    for chunks in [vec![chunk(json!({"content": "half"}), None)],
                   vec![chunk(json!({"content": "half"}), None), chunk(json!({}), Some("abort")), DONE]] {
        let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), chunks).await;
        assert_eq!(evs.last().unwrap().0, "response.failed");
        let r = final_response(&evs);
        assert_eq!(r["status"], "failed");
        assert!(r["error"].is_object(), "{r}");
    }
}

// ---------------------------------------------------------------- Codex-facing engine conventions

/// The engine's `reasoning.encrypted_content` blob: a fixed prefix, then the zlib-compressed
/// trace in padded URL-safe base64 (`encode_reasoning_state` in responses_adapters.py).
fn decode_reasoning_blob(blob: &str) -> Option<String> {
    use std::io::Read;
    let rest = blob.strip_prefix("sglang-reasoning-v1.")?;
    let raw = b64url_decode(rest)?;
    let mut s = String::new();
    flate2::read::ZlibDecoder::new(&raw[..]).read_to_string(&mut s).ok()?;
    Some(s)
}

/// Padded URL-safe base64, as Python's `base64.urlsafe_b64decode` accepts it.
fn b64url_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return None,
        };
        Some(u32::from(v))
    }
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::new();
    let last = bytes.len() / 4 - 1;
    for (n_chunk, chunk) in bytes.chunks(4).enumerate() {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && n_chunk != last) {
            return None;
        }
        let mut n = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            let v = if i >= 4 - pad { 0 } else { val(c)? };
            n = (n << 6) | v;
        }
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    Some(out)
}

#[tokio::test]
async fn reasoning_round_trips_through_encrypted_content() {
    let reply = chat_reply(json!({"role": "assistant", "reasoning_content": "think", "content": "done"}),
                           json!("stop"), usage());
    let (_, r) = buffered(json!({"model": MODEL, "input": "x", "include": ["reasoning.encrypted_content"]}),
                          reply.clone()).await;
    let rs = find_item(&r["output"], |i| i["type"] == "reasoning");
    let blob = rs["encrypted_content"].as_str().unwrap_or_else(|| panic!("no encrypted_content: {rs}"));
    assert_eq!(decode_reasoning_blob(blob).as_deref(), Some("think"), "{blob}");

    let (_, r) = buffered(json!({"model": MODEL, "input": "x"}), reply).await;
    let rs = find_item(&r["output"], |i| i["type"] == "reasoning");
    assert!(rs.get("encrypted_content").map_or(true, Value::is_null), "{rs}");

    // A store=false client replays only the blob the engine minted.
    let (st, _, chat) = convert(json!({"model": MODEL, "input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "id": "rs_1", "summary": [],
         "encrypted_content": "sglang-reasoning-v1.eJwryEnMAwAEOAGs"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "next"}]})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "answer", "reasoning_content": "plan"},
        {"role": "user", "content": "next"}])));
}

#[tokio::test]
async fn request_replays_reasoning_from_its_content() {
    let (st, _, chat) = convert(json!({"model": MODEL, "input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "id": "rs_1", "summary": [],
         "content": [{"type": "reasoning_text", "text": "plan"}]},
        {"role": "user", "content": "next"}]})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "reasoning_content": "plan"},
        {"role": "user", "content": "next"}])));
}

fn custom_tools() -> Value {
    json!([{"type": "custom", "name": "apply_patch", "description": "Apply a patch",
            "format": {"type": "text"}},
           {"type": "custom", "name": "sql", "description": "Run SQL",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"SELECT\""}}])
}

#[tokio::test]
async fn request_offers_custom_tools_as_single_string_functions() {
    let (st, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": custom_tools()})).await;
    assert_eq!(st, StatusCode::OK);
    let tools = chat["tools"].as_array().unwrap_or_else(|| panic!("no tools: {chat}"));
    assert_eq!(tools.len(), 2, "{chat}");
    for (name, desc, extra) in [("apply_patch", "Apply a patch", None), ("sql", "Run SQL", Some("start: \"SELECT\""))] {
        let f = &tools.iter().find(|t| t["function"]["name"] == name).unwrap_or_else(|| panic!("{name}"))["function"];
        assert_eq!(f["parameters"]["type"], "object");
        assert_eq!(f["parameters"]["properties"]["input"]["type"], "string", "{f}");
        assert!(f["parameters"]["required"].as_array().unwrap().iter().any(|r| r == "input"), "{f}");
        let d = f["description"].as_str().unwrap_or_default();
        assert!(d.starts_with(desc), "{d}");
        if let Some(e) = extra {
            assert!(d.contains(e), "the grammar must reach the model: {d}");
        }
    }
}

#[tokio::test]
async fn custom_tool_calls_come_back_as_custom_items() {
    let tools = json!([custom_tools()[0].clone()]);
    let (_, r) = buffered(json!({"model": MODEL, "input": "x", "tools": tools.clone()}),
        chat_reply(json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_x", "type": "function",
            "function": {"name": "apply_patch", "arguments": "{\"input\":\"*** Begin Patch\"}"}}]}),
            json!("tool_calls"), usage())).await;
    let item = find_item(&r["output"], |i| i["type"] == "custom_tool_call");
    assert_eq!(item["name"], "apply_patch");
    assert_eq!(item["input"], "*** Begin Patch");
    // The engine's custom_tool_call items carry no status; a router may add "completed".
    assert!(item.get("status").map_or(true, |s| s.is_null() || s == "completed"), "{item}");
    assert!(!item["call_id"].as_str().unwrap_or_default().is_empty());

    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true, "tools": tools}), vec![
        chunk(json!({"tool_calls": [{"index": 0, "id": "call_x", "type": "function",
              "function": {"name": "apply_patch", "arguments": "{\"input\":\"*** Be"}}]}), None),
        chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "gin Patch\"}"}}]}), Some("tool_calls")),
        usage_chunk(1, 1), DONE]).await;
    assert_eq!(evs.last().unwrap().0, "response.completed");
    assert_item_framing(&evs);
    let item = find_item(&final_response(&evs)["output"], |i| i["type"] == "custom_tool_call");
    assert_eq!(item["name"], "apply_patch");
    assert_eq!(item["input"], "*** Begin Patch");
}

#[tokio::test]
async fn request_replays_custom_tool_calls() {
    let (st, _, chat) = convert(json!({"model": MODEL, "tools": [custom_tools()[0].clone()], "input": [
        {"role": "user", "content": "patch it"},
        {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "*** Begin Patch"},
        {"type": "custom_tool_call_output", "call_id": "c1", "output": "done"}]})).await;
    assert_eq!(st, StatusCode::OK);
    let m = chat["messages"].as_array().unwrap();
    assert_eq!(m.len(), 3, "{chat}");
    let call = &m[1]["tool_calls"][0];
    assert_eq!(m[1]["role"], "assistant");
    assert_eq!(call["id"], "c1");
    assert_eq!(call["function"]["name"], "apply_patch");
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"input": "*** Begin Patch"}));
    assert_eq!(m[2], json!({"role": "tool", "tool_call_id": "c1", "content": "done"}));
}
