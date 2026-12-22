//! What `POST /v1/responses` does while a reply is still streaming: events reach the client as the
//! worker sends them, a slow client holds the worker back, a client that leaves frees the worker, a
//! worker that dies mid-stream ends the response once without a retry, and concurrent streams stay
//! separate. A custom tool's input is decoded as it arrives, wherever the worker cuts it, and an
//! event costs the same however long the response already is.

use crate::common::mock_worker::{MockWorker, StreamLog};
use crate::common::router::{Router, MODEL};
use crate::common::streaming::{chat_frames, role_frame, usage_frame};
use bytes::Bytes;
use futures::stream::{self, StreamExt};
use serde_json::{json, Value};
use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

type Event = (String, Value);

fn delta(fields: Value) -> Bytes {
    chat_frames(fields, None).into()
}

fn text(content: &str) -> Bytes {
    delta(json!({ "content": content }))
}

fn finish(reason: &str) -> Bytes {
    (chat_frames(json!({}), Some(reason)) + &usage_frame(1, 1) + "data: [DONE]\n\n").into()
}

fn cut() -> io::Result<Bytes> {
    Err(io::Error::other("worker died"))
}

fn request(input: &str) -> Value {
    json!({"model": MODEL, "input": input, "stream": true})
}

/// The kinds of streamed output: the chat delta that carries each, and the event it becomes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Text,
    Reasoning,
    ReasoningSummary,
    Arguments,
    CustomInput,
}

const KINDS: [Kind; 5] =
    [Kind::Text, Kind::Reasoning, Kind::ReasoningSummary, Kind::Arguments, Kind::CustomInput];

impl Kind {
    /// The first chunk of the output, before any of `piece`'s text.
    fn head(self) -> Bytes {
        let call = |name: &str| {
            let function = json!({"name": name, "arguments": "{\"input\":\""});
            json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": function}]})
        };
        match self {
            Kind::Arguments => delta(call("search")),
            Kind::CustomInput => delta(call("apply_patch")),
            _ => role_frame().into(),
        }
    }

    fn piece(self, text: &str) -> Bytes {
        match self {
            Kind::Text => delta(json!({ "content": text })),
            Kind::Reasoning | Kind::ReasoningSummary => delta(json!({ "reasoning_content": text })),
            Kind::Arguments | Kind::CustomInput => arguments(text),
        }
    }

    fn tail(self) -> Vec<Bytes> {
        match self {
            Kind::Arguments | Kind::CustomInput => vec![arguments("\"}"), finish("tool_calls")],
            _ => vec![finish("stop")],
        }
    }

    fn delta_event(self) -> &'static str {
        match self {
            Kind::Text => "response.output_text.delta",
            Kind::Reasoning => "response.reasoning_text.delta",
            Kind::ReasoningSummary => "response.reasoning_summary_text.delta",
            Kind::Arguments => "response.function_call_arguments.delta",
            Kind::CustomInput => "response.custom_tool_call_input.delta",
        }
    }

    /// Declares the tools only for the calls: with tools the engine holds a message back until it
    /// knows whether a call follows it.
    fn request(self) -> Value {
        let mut body = request("hi");
        match self {
            Kind::Text | Kind::Reasoning => {}
            Kind::ReasoningSummary => body["reasoning"] = json!({"summary": "auto"}),
            Kind::Arguments | Kind::CustomInput => {
                body["tools"] = json!([
                    {"type": "function", "name": "search",
                     "parameters": {"type": "object", "properties": {"input": {"type": "string"}}}},
                    {"type": "custom", "name": "apply_patch"}]);
            }
        }
        body
    }
}

fn arguments(piece: &str) -> Bytes {
    let function = json!({"name": null, "arguments": piece});
    delta(json!({"tool_calls": [{"index": 0, "id": null, "type": "function", "function": function}]}))
}

/// The events of a complete stream. Anything that is not a whole `event:`/`data:` pair ending in a
/// blank line, or is numbered out of order, is a torn or repeated event.
fn whole_events(body: &[u8]) -> Vec<Event> {
    let body = std::str::from_utf8(body).expect("the stream is UTF-8");
    assert!(body.ends_with("\n\n"), "the stream ends inside an event");
    let mut events = Vec::new();
    for block in body.trim_end_matches('\n').split("\n\n") {
        let (name, data) = block
            .split_once('\n')
            .and_then(|(e, d)| Some((e.strip_prefix("event: ")?, d.strip_prefix("data: ")?)))
            .unwrap_or_else(|| panic!("not one whole event: {:.200}", block));
        let data: Value = serde_json::from_str(data).expect("event data is JSON");
        assert_eq!(data["type"], name);
        assert_eq!(data["sequence_number"], events.len() as u64, "{name}");
        events.push((name.to_owned(), data));
    }
    events
}

fn is_terminal(name: &str) -> bool {
    ["response.completed", "response.incomplete", "response.failed"].contains(&name)
}

fn deltas(events: &[Event], kind: &str) -> String {
    let of_kind = events.iter().filter(|(name, _)| name == kind);
    of_kind.map(|(_, data)| data["delta"].as_str().unwrap()).collect()
}

/// Checks that `events` end with their only terminal event, `terminal`; returns its response.
fn ended_once<'a>(events: &'a [Event], terminal: &str) -> &'a Value {
    let ends: Vec<_> = events.iter().filter(|(name, _)| is_terminal(name)).collect();
    assert_eq!(ends.len(), 1, "terminal events: {ends:?}");
    let (name, data) = events.last().unwrap();
    assert_eq!(name, terminal);
    &data["response"]
}

/// Reads the reply until `needle` has arrived; the rest stays unread.
async fn read_until(res: &mut reqwest::Response, needle: &str) -> Vec<u8> {
    let mut got = Vec::new();
    let arrived = async {
        while !String::from_utf8_lossy(&got).contains(needle) {
            let chunk = res.chunk().await.expect("read the stream");
            got.extend_from_slice(&chunk.expect("the stream ended early"));
        }
    };
    tokio::time::timeout(Duration::from_secs(10), arrived)
        .await
        .unwrap_or_else(|_| panic!("{needle} did not arrive"));
    got
}

async fn await_closed(log: &StreamLog, count: usize) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while log.closed() < count {
        assert!(Instant::now() < deadline, "the worker is still streaming to the router");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn events_arrive_as_the_worker_sends_them() {
    const WORDS: [&str; 3] = ["one ", "two ", "three"];
    for kind in KINDS {
        let steps = Arc::new(Semaphore::new(0));
        let gate = steps.clone();
        let (worker, _) = MockWorker::start_scripted(move |_| {
            let gate = gate.clone();
            let first = [kind.head(), kind.piece(WORDS[0])].concat();
            let mut chunks = vec![Bytes::from(first), kind.piece(WORDS[1]), kind.piece(WORDS[2])];
            chunks.extend(kind.tail());
            stream::iter(chunks).then(move |chunk| {
                let gate = gate.clone();
                async move {
                    gate.acquire().await.unwrap().forget();
                    Ok(chunk)
                }
            })
        })
        .await;
        let router = Router::start(&[&worker.url], &[]).await;
        steps.add_permits(1);
        let mut res = router.open_stream("/v1/responses", &kind.request()).await;
        let mut body = Vec::new();
        // Each delta must arrive before the worker is allowed to send the next chunk.
        for word in WORDS {
            body.extend(read_until(&mut res, &format!("\"{word}\"")).await);
            steps.add_permits(1);
        }
        steps.add_permits(1);
        while let Some(chunk) = res.chunk().await.unwrap() {
            body.extend_from_slice(&chunk);
        }
        let events = whole_events(&body);
        ended_once(&events, "response.completed");
        let mut want = WORDS.concat();
        if kind == Kind::Arguments {
            want = format!("{{\"input\":\"{want}\"}}");
        }
        assert_eq!(deltas(&events, kind.delta_event()), want, "{kind:?}");
    }
}

/// A custom tool's input is a JSON string inside the call's arguments. However the worker cuts the
/// arguments, the deltas must add up to the decoded input; if the generation is cut off, they add up
/// to what could be decoded, and the finished item holds the same.
#[tokio::test]
async fn custom_input_is_decoded_wherever_the_arguments_are_cut() {
    const VALUE: &str = r#"*** a\n\t\"b\" \\d+ é \u00e9 \ud83d\ude00 \/end"#;
    let decode = |s: &str| serde_json::from_str::<String>(&format!("\"{s}\"")).ok();
    let input = decode(VALUE).unwrap();
    let (worker, _) = MockWorker::start_scripted(|request: Value| {
        // The request's text says how: "<characters per chunk> <characters before the cut-off>".
        let last = request["messages"].as_array().unwrap().last().unwrap().clone();
        let content = &last["content"];
        let how = content.as_str().or_else(|| content[0]["text"].as_str()).unwrap().to_owned();
        let (step, kept) = how.split_once(' ').unwrap();
        let (step, kept): (usize, usize) = (step.parse().unwrap(), kept.parse().unwrap());
        let value: Vec<char> = VALUE.chars().take(kept).collect();
        let mut chunks = vec![Kind::CustomInput.head()];
        chunks.extend(value.chunks(step).map(|c| arguments(&c.iter().collect::<String>())));
        if kept == VALUE.chars().count() {
            chunks.extend(Kind::CustomInput.tail());
        } else {
            chunks.push(finish("length"));
        }
        stream::iter(chunks).map(Ok)
    })
    .await;
    let router = Router::start(&[&worker.url], &[]).await;
    let whole = VALUE.chars().count();
    let runs = (1..=whole).map(|step| (step, whole)).chain((1..whole).map(|kept| (3, kept)));
    for (step, kept) in runs {
        let mut body = Kind::CustomInput.request();
        body["input"] = json!(format!("{step} {kept}"));
        let reply = router.send("POST", "/v1/responses", Some(body), &[]).await;
        let events = whole_events(&reply.2);
        let (end, want) = if kept == whole {
            ("response.completed", input.clone())
        } else {
            let sent: Vec<char> = VALUE.chars().take(kept).collect();
            let decoded = (0..=kept).rev().find_map(|n| decode(&sent[..n].iter().collect::<String>()));
            ("response.incomplete", decoded.unwrap())
        };
        let at = format!("{step} characters per chunk, {kept} of {whole}");
        let response = ended_once(&events, end);
        assert_eq!(deltas(&events, Kind::CustomInput.delta_event()), want, "{at}");
        let done = events.iter().find(|(name, _)| name == "response.custom_tool_call_input.done");
        assert_eq!(done.expect("a done event").1["input"], want, "{at}");
        assert_eq!(response["output"][0]["input"], want, "{at}");
    }
}

/// The worker offers far more than the router's stream queue and the sockets can hold. While the
/// client does not read, the worker must stop; when the client then leaves, its stream must close.
#[tokio::test]
async fn a_slow_client_holds_the_worker_back() {
    const CHUNK: usize = 64 * 1024;
    const CHUNKS: usize = 2048;
    let piece = text(&"x".repeat(CHUNK));
    let total = piece.len() * CHUNKS;
    let (worker, log) = MockWorker::start_scripted(move |_| {
        stream::iter(std::iter::repeat_n(piece.clone(), CHUNKS)).map(Ok)
    })
    .await;
    let router = Router::start(&[&worker.url], &[]).await;
    let mut res = router.open_stream("/v1/responses", &request("hi")).await;
    read_until(&mut res, "response.output_text.delta").await;
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut seen = 0;
    loop {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let sent = log.sent();
        assert!(sent < total / 2, "the router took {sent} of {total} bytes for an idle client");
        if sent == seen {
            break;
        }
        seen = sent;
        assert!(Instant::now() < deadline, "the worker never stopped: {sent} bytes");
    }
    drop(res);
    await_closed(&log, 1).await;
}

#[tokio::test]
async fn a_client_that_leaves_closes_the_worker_stream() {
    // The worker goes silent after one delta, so nothing but the client's exit can end the stream.
    let (worker, log) = MockWorker::start_scripted(|_| {
        stream::iter([Ok(text("partial"))]).chain(stream::pending())
    })
    .await;
    let router = Router::start(&[&worker.url], &[]).await;
    let mut open = Vec::new();
    for _ in 0..4 {
        let mut res = router.open_stream("/v1/responses", &request("hi")).await;
        read_until(&mut res, "partial").await;
        open.push(res);
    }
    assert_eq!(log.closed(), 0);
    drop(open);
    await_closed(&log, 4).await;
}

/// Both workers send part of a reply and die, one of them inside an SSE line. Whichever is picked,
/// the response fails once: nothing is retried on the other worker, repeated or torn.
#[tokio::test]
async fn a_worker_that_dies_mid_stream_fails_the_response_once() {
    for policy in [&[][..], &["--chat-routing", "reorg"][..]] {
        for torn in [false, true] {
            let script = move |_| {
                let mut items = vec![Ok(text("one ")), Ok(text("two"))];
                if torn {
                    let line = text("lost");
                    items.push(Ok(line.slice(..line.len() - 10)));
                }
                items.push(cut());
                // Separate writes, so the deltas are on the wire before the connection breaks.
                stream::iter(items).then(|item| async {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    item
                })
            };
            let (first, first_log) = MockWorker::start_scripted(script).await;
            let (second, second_log) = MockWorker::start_scripted(script).await;
            let mut flags = vec!["--retry-max-attempts", "3"];
            flags.extend(policy);
            let router = Router::start(&[&first.url, &second.url], &flags).await;
            let body = json!({"model": MODEL, "input": "hi", "stream": true});
            let reply = router.send("POST", "/v1/responses", Some(body), &[]).await;
            let events = whole_events(&reply.2);
            let response = ended_once(&events, "response.failed");
            assert_eq!(response["status"], "failed", "{policy:?} torn={torn}");
            assert_eq!(deltas(&events, "response.output_text.delta"), "one two");
            assert_eq!(first_log.requests() + second_log.requests(), 1, "{policy:?} torn={torn}");
        }
    }
}

#[tokio::test]
async fn concurrent_streams_stay_separate() {
    const CLIENTS: usize = 48;
    const WORDS: usize = 200;
    // The reply repeats the request's own text, one word at a time.
    let (worker, _) = MockWorker::start_scripted(|request: Value| {
        let last = request["messages"].as_array().unwrap().last().unwrap().clone();
        let content = &last["content"];
        let said = content.as_str().or_else(|| content[0]["text"].as_str()).unwrap().to_owned();
        let words = (0..WORDS).map(move |i| text(&format!("{said}/{i} ")));
        stream::iter(words.chain([finish("stop")])).then(|chunk| async {
            tokio::time::sleep(Duration::from_millis(1)).await;
            Ok(chunk)
        })
    })
    .await;
    let router = Router::start(&[&worker.url], &[]).await;
    let replies = (0..CLIENTS).map(|n| {
        let router = &router;
        async move {
            let who = format!("client-{n}");
            let reply = router.send("POST", "/v1/responses", Some(request(&who)), &[]).await;
            let events = whole_events(&reply.2);
            let response = ended_once(&events, "response.completed");
            let want: String = (0..WORDS).map(|i| format!("{who}/{i} ")).collect();
            assert_eq!(deltas(&events, "response.output_text.delta"), want);
            assert_eq!(response["output"][0]["content"][0]["text"], want);
        }
    });
    futures::future::join_all(replies).await;
}

/// Streaming four times as many tokens may take about four times as long, not sixteen: what the
/// router does for an event must not grow with the response so far. 32,000 tokens is one long
/// `apply_patch` call.
#[tokio::test]
async fn an_event_costs_the_same_however_long_the_response() {
    const SHORT: usize = 8_000;
    const LONG: usize = 32_000;
    const GROWTH: f64 = 8.0;
    for kind in KINDS {
        let (worker, _) = MockWorker::start_scripted(move |request: Value| {
            let count = ["max_completion_tokens", "max_tokens"].iter().find_map(|k| request[*k].as_u64());
            let pieces = std::iter::repeat_n(kind.piece("word"), count.unwrap() as usize);
            let chunks = [kind.head()].into_iter().chain(pieces).chain(kind.tail());
            stream::iter(chunks).map(Ok)
        })
        .await;
        let router = Router::start(&[&worker.url], &[]).await;
        let time = |count: usize| {
            let router = &router;
            let mut body = kind.request();
            body["max_output_tokens"] = json!(count);
            async move {
                let start = Instant::now();
                let mut res = router.open_stream("/v1/responses", &body).await;
                let mut size = 0;
                while let Some(chunk) = res.chunk().await.unwrap() {
                    size += chunk.len();
                }
                assert!(size > count * "word".len(), "{kind:?}: {size} bytes for {count} tokens");
                start.elapsed()
            }
        };
        let mut tries = Vec::new();
        // A second try, in case something else held up the first.
        while tries.len() < 2 && !matches!(tries.last(), Some((_, Some(_)))) {
            let short = time(SHORT).await.min(time(SHORT).await);
            let long = tokio::time::timeout(short.mul_f64(GROWTH), time(LONG)).await.ok();
            tries.push((short, long));
        }
        eprintln!("{kind:?}: {tries:?} for {SHORT} and {LONG} tokens");
        let done = tries.last().unwrap().1.is_some();
        assert!(done, "{kind:?}: {LONG} tokens take over {GROWTH} times as long as {SHORT}: {tries:?}");
    }
}
