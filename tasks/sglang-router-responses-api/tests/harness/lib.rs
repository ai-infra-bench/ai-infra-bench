//! Hidden tests for `POST /v1/responses`. Each test starts the candidate's `sgl-router` binary as
//! its own process under the `agent` user, serves it mock workers from this process, and checks
//! only what comes back over HTTP, so nothing the router does can change what is asserted here.
//! The other modules carry over the router's Base tests of the routes that must keep working
//! unchanged: `chat_routing` and `messages_api` for the routes `/v1/responses` shares code with,
//! and `generate_routing`, `openai_generate`, `embeddings_routing` and `proxy_forwarding` for the
//! engine routes and the forwarding they all use.
#![cfg(test)]

mod common;

mod chat_routing;
mod embeddings_routing;
mod generate_routing;
mod messages_api;
mod openai_generate;
mod proxy_forwarding;
mod responses_api;
mod responses_parity;
mod responses_routing;
mod responses_streaming;
