//! Hidden tests for `POST /v1/responses`. Each test starts the candidate's `sgl-router` binary as
//! its own process under the `agent` user, serves it mock workers from this process, and checks
//! only what comes back over HTTP, so nothing the router does can change what is asserted here.
//! `chat_routing` and `messages_api` carry over the router's Base tests for the routes that
//! `/v1/responses` shares code with.
#![cfg(test)]

mod common;

mod chat_routing;
mod messages_api;
mod responses_api;
mod responses_parity;
mod responses_routing;
