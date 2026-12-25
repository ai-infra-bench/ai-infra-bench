// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use serde_json::{json, Value};

use crate::common::router::MODEL;

/// The `data:` payloads of an SSE body, as Base's `common::streaming::parse_sse_data`.
pub fn parse_sse_data(raw: &[u8]) -> Vec<String> {
    let s = std::str::from_utf8(raw).unwrap_or("");
    s.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|l| l.to_string())
        .collect()
}

/// A delta as the engine's chat stream sends it: each kind names its own set of fields, and the
/// finish reason comes in a frame of its own, after the last delta.
pub fn chat_frames(delta: Value, finish: Option<&str>) -> String {
    let frame = |delta: &Value, finish: Option<&str>| {
        let is_call = delta.get("tool_calls").is_some();
        let mut full = match delta.get("reasoning_content") {
            _ if is_call => json!({"role": null, "content": null, "reasoning_content": null}),
            Some(_) => json!({}),
            None => json!({"reasoning_content": null}),
        };
        full.as_object_mut().unwrap().extend(delta.as_object().unwrap().clone());
        let mut chunk = chat_chunk(json!([{"index": 0, "delta": full, "logprobs": null,
                                           "finish_reason": finish, "matched_stop": null}]));
        if is_call {
            chunk["usage"] = Value::Null;
        }
        format!("data: {chunk}\n\n")
    };
    let mut frames = String::new();
    if finish.is_none() || delta != json!({}) {
        frames += &frame(&delta, None);
    }
    if finish.is_some() {
        frames += &frame(&json!({}), finish);
    }
    frames
}

/// The first frame of every stream.
pub fn role_frame() -> String {
    chat_frames(json!({"role": "assistant", "content": ""}), None)
}

/// The last frame before `[DONE]`.
pub fn usage_frame(prompt: u64, completion: u64) -> String {
    let usage = json!({"prompt_tokens": prompt, "completion_tokens": completion,
                       "total_tokens": prompt + completion, "prompt_tokens_details": null,
                       "reasoning_tokens": 0,
                       "completion_tokens_details": {"reasoning_tokens": 0}});
    let mut chunk = chat_chunk(json!([]));
    chunk["usage"] = usage;
    format!("data: {chunk}\n\n")
}

pub fn chat_chunk(choices: Value) -> Value {
    json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
           "choices": choices})
}
