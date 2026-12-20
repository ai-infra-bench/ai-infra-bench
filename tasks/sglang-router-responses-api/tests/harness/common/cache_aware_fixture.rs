// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The router's Base `tests/proxy/common/cache_aware_fixture.rs` as router flags and worker
//! `/server_info` replies, for the router process: a native `cache_aware` router for one model
//! whose id contains `deepseek-v4`, so the router attaches its built-in V4 chat formatter, with
//! prefixes from its local radix tree and a single cache candidate. Worker roles and OpenAI
//! settings come from `/server_info`, where introspection reads them.

use serde_json::json;

use crate::common::mock_worker::MockWorker;
use crate::common::router::Router;

pub const MODEL: &str = "deepseek-v4-tiny";

/// The ids Base's router forwards for a prompt of this model (`prompt_ids` in Base's tests): the
/// tiny tokenizer is byte-level and the V4 formatter adds no affixes.
pub const HI_IDS: &[u32] = &[104, 105];
pub const YO_IDS: &[u32] = &[121, 111];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Plain,
    Prefill,
    Decode,
}

const FLAGS: &[&str] = &[
    "--model-id",
    MODEL,
    "--policy",
    "cache_aware",
    "--cache-prefix-provider",
    "radix_tree",
    "--cache-affinity-min-matched-tokens",
    "0",
    "--cache-candidate-min-workers",
    "1",
    "--cache-candidate-ratio",
    "1.0",
    "--cache-candidate-max-workers",
    "1",
];

/// A cache-aware router over `workers`.
pub async fn radix_router(workers: &[(&MockWorker, Mode)]) -> Router {
    start(workers, false).await
}

/// [`radix_router`] whose workers report default OpenAI settings, so OpenAI completions go
/// through `/generate`.
pub async fn openai_router(workers: &[(&MockWorker, Mode)]) -> Router {
    start(workers, true).await
}

async fn start(workers: &[(&MockWorker, Mode)], openai: bool) -> Router {
    for &(worker, mode) in workers {
        let mut info = json!({"served_model_name": MODEL});
        match mode {
            Mode::Plain => {}
            Mode::Prefill => {
                info["disaggregation_mode"] = json!("prefill");
                info["disaggregation_bootstrap_port"] = json!(8997);
            }
            Mode::Decode => info["disaggregation_mode"] = json!("decode"),
        }
        if openai {
            // Introspection reads OpenAI settings only when the engine reports this field.
            info["incremental_streaming_output"] = json!(false);
        }
        worker.set_server_info(info);
    }
    let urls: Vec<&str> = workers
        .iter()
        .map(|(worker, _)| worker.url.as_str())
        .collect();
    Router::start(&urls, FLAGS).await
}

/// An rid the router mints for abort-on-disconnect: 32 lowercase hex digits.
pub fn is_engine_shaped_rid(rid: &str) -> bool {
    rid.len() == 32
        && rid
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
