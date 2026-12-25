// Hidden parity tests for POST /v1/responses: the router must give a client what the engine's
// own /v1/responses gives for the same request and model output.

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::common::cache_aware_fixture;
use crate::common::mock_worker::MockWorker;
use crate::common::router::{make_readable, router_readable_dir, tiny_tokenizer, Router, MODEL};
use crate::common::streaming::{chat_chunk, chat_frames, role_frame, usage_frame};

async fn build_ctx(url: String) -> Router {
    Router::start(&[&url], &[]).await
}

async fn send(
    ctx: Router,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, String, Vec<u8>) {
    ctx.send(method, path, body, &[]).await
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn chunk(delta: Value, finish: Option<&str>) -> &'static str {
    leak(chat_frames(delta, finish))
}

fn usage_chunk(p: u64, c: u64) -> &'static str {
    leak(usage_frame(p, c))
}

const DONE: &str = "data: [DONE]\n\n";

fn tool_delta(index: u64, id_name: Option<(&str, &str)>, args: &str) -> Value {
    let mut call = json!({"index": index, "id": null, "type": "function",
                          "function": {"name": null, "arguments": args}});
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
    let (st, _, body) = send(build_ctx(mock.url.clone()).await, "POST", "/v1/responses", Some(req)).await;
    let body = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
    (st, body, sent(&mock))
}

/// Serves `reply` as the engine's buffered chat completion and returns the Responses body.
async fn buffered(req: Value, reply: Value) -> (StatusCode, Value) {
    let mock = MockWorker::start_returning_error(StatusCode::OK, reply).await;
    let (st, _, body) = send(build_ctx(mock.url.clone()).await, "POST", "/v1/responses", Some(req)).await;
    (st, serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null))
}

/// Streams `chunks` as the engine's chat SSE reply; returns the events and the chat request.
async fn streamed(req: Value, chunks: Vec<&'static str>) -> (Vec<(String, Value)>, Value) {
    let mut frames = vec![leak(role_frame())];
    frames.extend(chunks);
    let mock = MockWorker::start(frames).await;
    let (st, ct, body) = send(build_ctx(mock.url.clone()).await, "POST", "/v1/responses", Some(req)).await;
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
/// and the terminal response lists exactly the finished items.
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
        let done = evs.iter().find(|(e, d)| e == "response.output_item.done" && item_id_of(e, d) == id);
        assert_eq!(done.unwrap().1["item"], *item, "the finished item differs from the response's");
        for (e, d) in evs.iter().filter(|(e, d)| item_id_of(e, d) == id) {
            assert_eq!(d["output_index"], pos as u64, "{e} of {id} has the wrong output_index");
        }
    }
}

/// The events of the output items as `<name>: <what it carries>`: an item's type and `phase`, or a
/// piece of its text, arguments or input.
fn outline(evs: &[(String, Value)]) -> Vec<String> {
    let of_items = &evs[2..evs.len() - 1];
    of_items.iter().map(|(name, data)| {
        let item = &data["item"];
        let carried = [&item["type"], &item["phase"], &data["delta"], &data["text"], &data["arguments"],
                       &data["input"]];
        let carried: Vec<&str> = carried.iter().filter_map(|v| v.as_str()).collect();
        format!("{}: {}", name.trim_start_matches("response."), carried.join(" "))
    }).collect()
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

/// The tools of a chat request. An absent `strict` means `false`.
fn offered_tools(chat: &Value) -> Value {
    let mut tools = strip_nulls(chat.get("tools").unwrap_or(&Value::Null));
    for tool in tools.as_array_mut().into_iter().flatten() {
        if tool["function"]["strict"] == false {
            tool["function"].as_object_mut().unwrap().remove("strict");
        }
    }
    tools
}

/// Chat messages compared the way a chat template sees them: a content list of one text part
/// equals its string, a null field (or empty content) equals an absent one, an image's URL equals
/// the object that holds it at `detail: "auto"`, and a call's arguments equal their JSON text.
/// Templates join several text parts in different ways, so those stay a list.
pub(crate) fn norm_messages(messages: &Value) -> Value {
    let norm = |m: &Value| -> Value {
        let mut out = serde_json::Map::new();
        for (k, v) in m.as_object().unwrap() {
            if v.is_null() || (k == "content" && v == "") {
                continue;
            }
            if let (true, Some([part])) = (k == "content", v.as_array().map(Vec::as_slice)) {
                if part["type"] == "text" {
                    out.insert(k.clone(), part["text"].clone());
                    continue;
                }
            }
            let mut v = v.clone();
            for item in v.as_array_mut().into_iter().flatten() {
                if k == "content" && item["type"] == "image_url" {
                    if item["image_url"].is_string() {
                        item["image_url"] = json!({"url": item["image_url"]});
                    }
                    if item["image_url"]["detail"].is_null() {
                        item["image_url"]["detail"] = json!("auto");
                    }
                } else if k == "tool_calls" {
                    item["function"]["arguments"] = call_arguments(item);
                }
            }
            out.insert(k.clone(), v);
        }
        Value::Object(out)
    };
    Value::Array(messages.as_array().unwrap().iter().map(norm).collect())
}

/// The arguments of a replayed call, which chat takes as JSON text or as an object.
fn call_arguments(call: &Value) -> Value {
    match &call["function"]["arguments"] {
        Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
        arguments => arguments.clone(),
    }
}

/// Chat takes the effort by itself or in a `reasoning` object.
fn effort(chat: &Value) -> Value {
    [&chat["reasoning_effort"], &chat["reasoning"]["effort"]].into_iter()
        .find(|e| !e.is_null()).cloned().unwrap_or(Value::Null)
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
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "prev"}]},
        {"role": "user", "content": "again"}]})).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "system", "content": "sys\n\nDeveloper instructions:\ndev note"},
        {"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "auto"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}}]},
        {"role": "assistant", "content": "prev"},
        {"role": "user", "content": "again"}])));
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
    assert_eq!(offered_tools(&chat), json!([chat_weather_tool()]));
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
        let got = call_arguments(&chat["messages"][0]["tool_calls"][0]);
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
    assert_eq!(offered_tools(&chat), json!([chat_weather_tool()]));

    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": [weather_tool()],
        "tool_choice": {"type": "function", "name": "get_weather"}})).await;
    assert_eq!(strip_nulls(&chat["tool_choice"]), json!({"type": "function", "function": {"name": "get_weather"}}));

    let (_, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": [weather_tool()],
        "tool_choice": "none", "parallel_tool_calls": false})).await;
    assert_eq!(chat["tool_choice"], "none");
    assert_eq!(chat["parallel_tool_calls"], false);
}

/// The engine takes OpenAI's built-in tools and `namespace` groups, but offers the model none of
/// them and cannot force one.
#[tokio::test]
async fn request_offers_only_the_tools_the_engine_offers() {
    let built_in = json!([
        {"type": "web_search"},
        {"type": "code_interpreter", "container": {"type": "auto"}},
        {"type": "namespace", "name": "crm", "description": "CRM", "tools": [
            {"type": "function", "name": "lookup", "parameters": {"type": "object"}}]}]);
    let mut tools = built_in.as_array().unwrap().clone();
    tools.push(weather_tool());
    tools.push(json!({"type": "function", "name": "ping"}));
    let (st, body, chat) = convert(json!({"model": MODEL, "input": "x", "tools": tools,
                                          "tool_choice": {"type": "web_search"}})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(offered_tools(&chat), json!([
        chat_weather_tool(), {"type": "function", "function": {"name": "ping"}}]));
    assert!(chat.get("tool_choice").is_none() || chat["tool_choice"] == "auto", "{chat}");

    let (st, body, chat) = convert(json!({"model": MODEL, "input": "x", "tools": built_in})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let offered = offered_tools(&chat);
    assert!(offered.is_null() || offered == json!([]), "{offered}");
}

/// Adjacent assistant items are one turn, unless their `phase` differs.
#[tokio::test]
async fn request_joins_the_assistant_items_of_one_turn() {
    let said = |text: &str| json!({"type": "message", "role": "assistant",
                                   "content": [{"type": "output_text", "text": text}]});
    let in_phase = |phase: &str, text: &str| json!({"role": "assistant", "phase": phase, "content": text});
    let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "get_weather",
                                 "arguments": "{}"});
    let output = |id: &str| json!({"type": "function_call_output", "call_id": id, "output": "sunny"});
    let (st, body, chat) = convert(json!({"model": MODEL, "tools": [weather_tool()], "input": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "A."}, {"role": "assistant", "content": "B."},
        call("c1"), call("c2"), output("c1"), output("c2"),
        said("C."), said("D."),
        {"role": "user", "content": "again"},
        in_phase("commentary", "Let me look."), call("c3"), output("c3"),
        in_phase("commentary", "Found it."), in_phase("final_answer", "Sunny."),
        {"role": "user", "content": "thanks"}]})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let chat_call = |id: &str| json!({"id": id, "type": "function",
                                      "function": {"name": "get_weather", "arguments": "{}"}});
    let chat_output = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": "sunny"});
    assert_eq!(norm_messages(&chat["messages"]), norm_messages(&json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "A.\n\nB.", "tool_calls": [chat_call("c1"), chat_call("c2")]},
        chat_output("c1"), chat_output("c2"),
        {"role": "assistant", "content": [{"type": "text", "text": "C."}, {"type": "text", "text": "D."}]},
        {"role": "user", "content": "again"},
        {"role": "assistant", "phase": "commentary", "content": "Let me look.",
         "tool_calls": [chat_call("c3")]},
        chat_output("c3"),
        in_phase("commentary", "Found it."), in_phase("final_answer", "Sunny."),
        {"role": "user", "content": "thanks"}])));
}

/// A tool's output may be a list of parts; the model gets its text.
#[tokio::test]
async fn request_flattens_tool_output_lists() {
    let parts = json!([{"type": "input_text", "text": "sun"},
                       {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                       {"type": "input_text", "text": "ny"}]);
    let (st, body, chat) = convert(json!({"model": MODEL, "tools": [weather_tool(), {"type": "custom", "name": "sh"}],
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": parts},
            {"type": "custom_tool_call", "call_id": "c2", "name": "sh", "input": "ls"},
            {"type": "custom_tool_call_output", "call_id": "c2", "output": parts}]})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    for (at, id) in [(1, "c1"), (3, "c2")] {
        assert_eq!(norm_messages(&chat["messages"])[at],
                   json!({"role": "tool", "tool_call_id": id, "content": "sunny"}));
    }
}

/// The effort of a `reasoning` object that names none is `medium`, and the engine knows tiers that
/// OpenAI does not.
#[tokio::test]
async fn request_maps_reasoning_effort() {
    for (reasoning, want) in [
        (None, Value::Null),
        (Some(json!({"summary": "auto"})), json!("medium")),
        (Some(json!({"effort": "ultra"})), json!("ultra")),
    ] {
        let mut request = json!({"model": MODEL, "input": "x"});
        if let Some(reasoning) = &reasoning {
            request["reasoning"] = reasoning.clone();
        }
        let (st, body, chat) = convert(request).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(effort(&chat), want, "{reasoning:?}");
    }
}

/// Without a `temperature`, the engine's `/v1/responses` samples at the one of the model's
/// generation config if the server uses that, and otherwise at 0.7, where its chat route samples
/// at 1.0.
#[tokio::test]
async fn request_samples_at_the_engines_default_temperature() {
    for (source, configured, requested, want) in [
        ("model", None, None, 0.7),
        ("model", Some(0.6), None, 0.6),
        ("openai", Some(0.6), None, 0.7),
        ("openai", None, Some(0.2), 0.2),
    ] {
        let dir = router_readable_dir();
        let tokenizer = dir.path().join("tokenizer.json");
        std::fs::copy(tiny_tokenizer(), &tokenizer).unwrap();
        make_readable(&tokenizer);
        if let Some(t) = configured {
            let config = dir.path().join("generation_config.json");
            std::fs::write(&config, json!({"temperature": t}).to_string()).unwrap();
            make_readable(&config);
        }
        let engine = MockWorker::start(vec![]).await;
        // With its settings known, the chat request goes through the worker's `/generate`.
        engine.set_server_info(json!({"served_model_name": cache_aware_fixture::MODEL,
            "incremental_streaming_output": false, "sampling_defaults": source}));
        let flags = ["--model-id", cache_aware_fixture::MODEL,
                     "--tokenizer-path", tokenizer.to_str().unwrap()];
        let router = Router::start(&[&engine.url], &flags).await;
        let mut body = json!({"model": cache_aware_fixture::MODEL, "input": "hi"});
        if let Some(t) = requested {
            body["temperature"] = json!(t);
        }
        let (st, _, reply) = send(router, "POST", "/v1/responses", Some(body)).await;
        assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&reply));
        let sent = engine.captured_json().await;
        let sampled = match sent.get("sampling_params") {
            Some(params) => params["temperature"].clone(),
            // A request the router does not lower: the worker's chat route fills in its default.
            None => match sent.get("temperature").filter(|t| !t.is_null()) {
                Some(t) => t.clone(),
                None => json!(configured.filter(|_| source == "model").unwrap_or(1.0)),
            },
        };
        assert_eq!(sampled, want, "{source} defaults, generation config {configured:?}: {sent}");
    }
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
    assert_eq!(effort(&chat), "low");
    assert_eq!(body["max_output_tokens"], 64);
    assert_eq!(body["temperature"], 0.2);
}

/// The engine's Responses do not have these options of the chat API, so they change nothing.
#[tokio::test]
async fn request_drops_options_the_engine_ignores() {
    let options = json!({"n": 2, "seed": 1, "logit_bias": {"5": 1}, "min_tokens": 4});
    let mut request = json!({"model": MODEL, "input": "x"});
    request.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
    let (st, body, chat) = convert(request).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    for (option, value) in options.as_object().unwrap() {
        assert_ne!(chat[option], *value, "`{option}` must not reach the model: {chat}");
    }
}

/// The engine answers each of these with a 200.
#[tokio::test]
async fn requests_the_engine_accepts_are_not_refused() {
    for more in [
        json!({"input": ""}),
        json!({"input": [{"role": "user", "content": ""}]}),
        json!({"top_logprobs": 0}),
        json!({"background": false, "store": true, "previous_response_id": null, "conversation": null}),
        json!({"include": ["file_search_call.results"]}),
        json!({"truncation": "auto", "service_tier": "flex", "max_tool_calls": 1, "metadata": {"a": "b"}}),
        json!({"tools": [{"type": "web_search"}], "tool_choice": "auto"}),
    ] {
        let mut request = json!({"model": MODEL, "input": "x"});
        request.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (st, body, chat) = convert(request).await;
        assert_eq!(st, StatusCode::OK, "{more}: {body}");
        assert!(chat.is_object(), "{more} must reach a worker");
    }
}

#[tokio::test]
async fn stateless_and_unsupported_requests_are_refused_before_any_worker() {
    for req in [
        json!({"model": MODEL, "input": "x", "previous_response_id": "resp_1"}),
        json!({"model": MODEL, "input": "x", "conversation": {"id": "conv_1"}}),
        json!({"model": MODEL, "input": "x", "background": true}),
        json!({"model": MODEL, "input": [{"type": "item_reference", "id": "msg_1"}]}),
        json!({"model": MODEL, "input": "x", "include": ["bogus.value"]}),
        json!({"model": MODEL, "input": "x", "include": ["message.output_text.logprobs"]}),
        json!({"model": MODEL, "prompt": {"id": "pmpt_1"}}),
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
        let (st, _, body) = send(build_ctx(mock.url.clone()).await, method, path, None).await;
        assert_eq!(st, StatusCode::NOT_IMPLEMENTED, "{method} {path}");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["error"].is_object(), "{method} {path}: {v}");
        assert!(sent(&mock).is_null());
    }
}

#[tokio::test]
async fn engine_errors_keep_the_openai_envelope() {
    let long = format!("bad schema: {}", "x".repeat(600));
    let refusing = MockWorker::start_returning_error(StatusCode::BAD_REQUEST, json!({"object": "error",
        "message": long, "type": "BadRequestError", "param": "text", "code": 400})).await;
    let broken = MockWorker::start_returning_error(StatusCode::INTERNAL_SERVER_ERROR, json!({"object": "error",
        "message": "CUDA error: secret path /x", "type": "InternalServerError", "code": 500})).await;
    for stream in [false, true] {
        let body = json!({"model": MODEL, "input": "x", "stream": stream});
        let (st, _, b) = send(build_ctx(refusing.url.clone()).await, "POST", "/v1/responses",
                              Some(body.clone())).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "stream={stream}");
        let v: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(v["error"]["message"], long, "stream={stream}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "text");
        assert_eq!(v["error"]["code"], 400);

        let (st, _, b) = send(build_ctx(broken.url.clone()).await, "POST", "/v1/responses", Some(body)).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "stream={stream}");
        let v: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(v["error"]["type"], "server_error");
        assert!(v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()), "{v}");
        assert!(!v.to_string().contains("CUDA") && !v.to_string().contains("secret"), "{v}");
    }
}

// ---------------------------------------------------------------- buffered replies

fn usage() -> Value {
    json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
           "prompt_tokens_details": {"cached_tokens": 4}, "reasoning_tokens": 2,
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
    assert_eq!(out[1]["phase"], "final_answer");
    assert_eq!(out[1]["content"][0]["type"], "output_text");
    assert_eq!(out[1]["content"][0]["text"], "done");
    assert_eq!(r["usage"]["input_tokens"], 10);
    assert_eq!(r["usage"]["output_tokens"], 5);
    assert_eq!(r["usage"]["total_tokens"], 15);
    assert_eq!(r["usage"]["input_tokens_details"]["cached_tokens"], 4);
    assert_eq!(r["usage"]["output_tokens_details"]["reasoning_tokens"], 2);
}

// The engine's Responses always count the cached prompt tokens. Its chat completions put them in
// `usage` only under --enable-cache-report; a request can also ask for them.
#[tokio::test]
async fn usage_counts_cached_tokens_without_the_cache_report() {
    let ext = json!({"cached_tokens_details": {"device": 4, "host": 2}});
    let mut reply = chat_reply(json!({"role": "assistant", "content": "done"}), json!("stop"),
        json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
               "prompt_tokens_details": null, "reasoning_tokens": 0}));
    reply["sglext"] = ext.clone();
    reply["choices"][0]["meta_info"] = json!({"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 6});
    let mock = MockWorker::start_returning_error(StatusCode::OK, reply).await;
    let (st, _, body) = send(build_ctx(mock.url.clone()).await, "POST", "/v1/responses",
        Some(json!({"model": MODEL, "input": "x"}))).await;
    assert_eq!(st, StatusCode::OK);
    let asked = sent(&mock);
    assert!(asked["return_cached_tokens_details"] == true || asked["return_meta_info"] == true,
            "the worker was not asked for the cached tokens: {asked}");
    let r: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(r["usage"]["input_tokens_details"]["cached_tokens"], 6, "{r}");

    let mut last = chat_chunk(json!([]));
    last["usage"] = Value::Null;
    last["sglext"] = ext;
    let (evs, asked) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), vec![
        chunk(json!({"role": "assistant", "content": "done"}), None),
        chunk(json!({}), Some("stop")),
        leak(format!("data: {last}\n\n")),
        usage_chunk(10, 5),
        DONE,
    ]).await;
    assert_eq!(asked["return_cached_tokens_details"], true, "the worker was not asked: {asked}");
    let usage = &final_response(&evs)["usage"];
    assert_eq!(usage["input_tokens"], 10, "{usage}");
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 6, "{usage}");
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
async fn buffered_tool_calls() {
    let (_, r) = buffered(json!({"model": MODEL, "input": "x", "tools": [weather_tool()]}),
        chat_reply(json!({"role": "assistant", "content": "let me check",
                          "tool_calls": [tool_call("call_a", "get_weather", "{\"city\":\"bj\"}"),
                                         tool_call("call_b", "get_weather", "{\"city\":\"sh\"}")]}),
                   json!("tool_calls"), usage())).await;
    assert_eq!(r["status"], "completed");
    let out = &r["output"];
    assert_eq!(out.as_array().unwrap().len(), 3, "{r}");
    assert_eq!(out[0]["type"], "message");
    assert_eq!(out[0]["phase"], "commentary", "a call follows the message");
    assert_eq!(out[0]["content"][0]["text"], "let me check");
    for (at, args) in [(1, "{\"city\":\"bj\"}"), (2, "{\"city\":\"sh\"}")] {
        assert_eq!(out[at], *call_item(out, "get_weather", Some(args)));
        assert_eq!(out[at]["status"], "completed");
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
    let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true, "tools": [weather_tool()]}), vec![
        chunk(json!({"content": "check"}), None), chunk(json!({"content": "ing"}), None),
        chunk(tool_delta(0, Some(("call_a", "get_weather")), ""), None),
        chunk(tool_delta(0, None, "{\"city\":"), None), chunk(tool_delta(0, None, "\"bj\"}"), None),
        chunk(tool_delta(1, Some(("call_b", "get_weather")), "{\"city\":\"sh\"}"), Some("tool_calls")),
        usage_chunk(3, 9), DONE]).await;
    assert_eq!(outline(&evs), [
        "output_item.added: message commentary",
        "content_part.added: ",
        "output_text.delta: check",
        "output_text.delta: ing",
        "output_text.done: checking",
        "content_part.done: ",
        "output_item.done: message commentary",
        "output_item.added: function_call",
        "function_call_arguments.delta: {\"city\":",
        "function_call_arguments.delta: \"bj\"}",
        "function_call_arguments.done: {\"city\":\"bj\"}",
        "output_item.done: function_call",
        "output_item.added: function_call",
        "function_call_arguments.delta: {\"city\":\"sh\"}",
        "function_call_arguments.done: {\"city\":\"sh\"}",
        "output_item.done: function_call"]);
    assert_item_framing(&evs);
    assert_eq!(evs.last().unwrap().0, "response.completed");
    let r = final_response(&evs);
    for args in ["{\"city\":\"bj\"}", "{\"city\":\"sh\"}"] {
        let item = call_item(&r["output"], "get_weather", Some(args));
        assert_eq!(item["status"], "completed");
        let added = evs.iter().find(|(e, d)| e == "response.output_item.added" && d["item"]["id"] == item["id"]);
        let added = &added.unwrap().1["item"];
        assert_eq!(added["call_id"], item["call_id"], "call_id must not change mid-stream");
        assert_eq!(added["name"], "get_weather");
    }
}

/// One step of the model can hold the rest of a call and the text after it. The chat stream then
/// sends that text ahead of the arguments, which take several chunks. The engine's own Responses
/// finish the call before they open the message.
#[tokio::test]
async fn stream_text_inside_a_call_follows_the_call() {
    let named = |i, id_name| chunk(tool_delta(i, Some(id_name), ""), None);
    let args = |i, piece| chunk(tool_delta(i, None, piece), None);
    let text = |piece: &str| chunk(json!({ "content": piece }), None);
    let end = || [chunk(json!({}), Some("tool_calls")), usage_chunk(3, 9), DONE];
    let call = [
        "output_item.added: function_call",
        "function_call_arguments.done: {\"city\": \"Paris\", \"days\": 2}",
        "output_item.done: function_call",
    ];

    // Both as the `qwen3_coder` tool parser cuts them: a call and an answer, then two calls.
    let answer = vec![named(0, ("call_a", "get_weather")), text("\nThat is"), args(0, "{"),
        args(0, "\"city\": \"Paris\""), args(0, ", \"days\": 2"), args(0, "}"), text(" all.")];
    let another = vec![named(0, ("call_a", "get_weather")), args(0, "{"), args(0, "\"city\": \"Paris\""),
        text("\nand then "), args(0, ", \"days\": 2"), args(0, "}"),
        named(1, ("call_b", "get_time")), args(1, "{"), args(1, "\"tz\": \"CET\""), args(1, "}")];
    for (chunks, rest) in [
        (answer, vec![
            "output_item.added: message final_answer",
            "output_text.done: \nThat is all.",
            "output_item.done: message final_answer"]),
        (another, vec![
            "output_item.added: message commentary",
            "output_text.done: \nand then ",
            "output_item.done: message commentary",
            "output_item.added: function_call",
            "function_call_arguments.done: {\"tz\": \"CET\"}",
            "output_item.done: function_call"]),
    ] {
        let request = json!({"model": MODEL, "input": "x", "stream": true, "tools": [weather_tool(),
            {"type": "function", "name": "get_time"}]});
        let (evs, _) = streamed(request, [chunks, end().to_vec()].concat()).await;
        assert_item_framing(&evs);
        let order: Vec<String> = outline(&evs).into_iter()
            .filter(|line| !line.contains(".delta: ") && !line.starts_with("content_part.")).collect();
        assert_eq!(order, [call.to_vec(), rest].concat());
    }
}

#[tokio::test]
async fn stream_cut_off_marks_the_truncated_call() {
    let status = |r: &Value, pick: &dyn Fn(&Value) -> bool| find_item(&r["output"], |i| pick(i))["status"].clone();
    let is_call = |name: &'static str| move |i: &Value| i["type"] == "function_call" && i["name"] == name;
    let is_msg = |i: &Value| i["type"] == "message";

    let request = json!({"model": MODEL, "input": "x", "stream": true, "tools": [
        {"type": "function", "name": "f"}, {"type": "function", "name": "g"}]});
    let (evs, _) = streamed(request.clone(), vec![
        chunk(tool_delta(0, Some(("call_a", "f")), "{}"), None),
        chunk(json!({"content": "after the call"}), Some("length")), usage_chunk(3, 9), DONE]).await;
    assert_eq!(evs.last().unwrap().0, "response.incomplete");
    let r = final_response(&evs);
    assert_eq!(r["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(status(r, &is_call("f")), "completed");
    let msg = status(r, &is_msg);
    assert!(msg == "completed" || msg == "incomplete", "{msg}");
    assert_item_framing(&evs);

    let (evs, _) = streamed(request, vec![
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
    let error = json!({"error": {"object": "error", "message": "CUDA error: secret path /x",
                                 "type": "INTERNAL_SERVER_ERROR", "param": null, "code": 500}});
    let error = leak(format!("data: {error}\n\n"));
    let half = || chunk(json!({"content": "half"}), None);
    for chunks in [vec![half()], vec![half(), chunk(json!({}), Some("abort")), DONE],
                   vec![half(), error, DONE], vec![half(), error, usage_chunk(3, 1), DONE]] {
        let (evs, _) = streamed(json!({"model": MODEL, "input": "x", "stream": true}), chunks).await;
        let ends = ["response.completed", "response.incomplete", "response.failed"];
        let ended = evs.iter().position(|(e, _)| ends.contains(&e.as_str()));
        assert_eq!(ended, Some(evs.len() - 1), "the response must end once");
        assert_eq!(evs[evs.len() - 1].0, "response.failed");
        let r = final_response(&evs);
        assert_eq!(r["status"], "failed");
        assert!(r["error"].is_object(), "{r}");
        assert!(!r.to_string().contains("CUDA") && !r.to_string().contains("secret"), "{r}");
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
    let mut tools = custom_tools();
    tools.as_array_mut().unwrap().push(json!({"type": "custom", "name": "sh"}));
    let (st, _, chat) = convert(json!({"model": MODEL, "input": "x", "tools": tools,
                                       "tool_choice": {"type": "custom", "name": "sql"}})).await;
    assert_eq!(st, StatusCode::OK);
    let parameters = json!({"type": "object", "properties": {"input": {"type": "string",
                                "description": "The freeform text payload for this tool."}},
                            "required": ["input"], "additionalProperties": false});
    let function = |name: &str, description: Option<&str>| {
        let mut function = json!({"name": name, "parameters": parameters});
        if let Some(description) = description {
            function["description"] = json!(description);
        }
        json!({"type": "function", "function": function})
    };
    assert_eq!(offered_tools(&chat), json!([
        function("apply_patch", Some("Apply a patch")),
        function("sql", Some("Run SQL\n\nThe payload must conform to this lark grammar:\nstart: \"SELECT\"")),
        function("sh", None)]));
    assert_eq!(strip_nulls(&chat["tool_choice"]), json!({"type": "function", "function": {"name": "sql"}}));
}

/// A call to a custom tool returns the text inside the arguments' one string, whatever the model
/// named it, or the arguments themselves if the model did not write JSON.
#[tokio::test]
async fn custom_tool_calls_come_back_as_custom_items() {
    let request = |stream: bool| json!({"model": MODEL, "input": "x", "stream": stream,
                                        "tools": [custom_tools()[0].clone()]});
    let check = |item: &Value, args: &str| {
        assert_eq!(item["type"], "custom_tool_call", "{args}: {item}");
        assert_eq!(item["name"], "apply_patch");
        assert_eq!(item["input"], "*** Begin Patch", "{args}: {item}");
        // The engine's custom_tool_call items carry no status; a router may add "completed".
        assert!(item.get("status").map_or(true, |s| s.is_null() || s == "completed"), "{item}");
        assert!(!item["call_id"].as_str().unwrap_or_default().is_empty());
    };
    for args in ["{\"input\":\"*** Begin Patch\"}", "{\"patch\":\"*** Begin Patch\"}", "*** Begin Patch"] {
        let (_, r) = buffered(request(false), chat_reply(
            json!({"role": "assistant", "content": null, "tool_calls": [tool_call("call_x", "apply_patch", args)]}),
            json!("tool_calls"), usage())).await;
        assert_eq!(r["output"].as_array().unwrap().len(), 1, "{r}");
        check(&r["output"][0], args);

        let (first, rest) = args.split_at(args.len() - 7);
        let (evs, _) = streamed(request(true), vec![
            chunk(tool_delta(0, Some(("call_x", "apply_patch")), first), None),
            chunk(tool_delta(0, None, rest), Some("tool_calls")), usage_chunk(1, 1), DONE]).await;
        assert_eq!(evs.last().unwrap().0, "response.completed");
        assert_item_framing(&evs);
        let output = &final_response(&evs)["output"];
        check(&output[0], args);
        let id = output[0]["id"].as_str().unwrap();
        let names = item_events(&evs, id);
        assert_eq!(names[names.len() - 2], "response.custom_tool_call_input.done", "{args}: {names:?}");
        let deltas: String = evs.iter().filter(|(e, _)| e == "response.custom_tool_call_input.delta")
            .map(|(_, d)| d["delta"].as_str().unwrap()).collect();
        assert_eq!(deltas, "*** Begin Patch", "{args}");
    }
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
    assert_eq!(call_arguments(call), json!({"input": "*** Begin Patch"}));
    assert_eq!(norm_messages(&chat["messages"])[2],
               json!({"role": "tool", "tool_call_id": "c1", "content": "done"}));
}
