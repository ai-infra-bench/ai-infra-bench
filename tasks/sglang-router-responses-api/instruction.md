# Serve the OpenAI Responses API in sgl-router

Codex and the `openai` SDK's `responses.create` work against an SGLang engine but not through
`sgl-router` (in `sgl-router/`): the router answers `POST /v1/responses` with
`501 unsupported_endpoint`. Make the router serve it, so that all of this holds:

- A client can't tell the router from the engine. For the same request and the same model output,
  buffered or streamed, the model gets the same prompt and options as from this checkout's Python
  engine on `/v1/responses`, and the client gets the same items, statuses, usage, errors and stream
  events in the same order. Only the response, item and call IDs are the router's own. Models that
  have a Responses path of their own in the engine (gpt-oss, Muse and Beam) are out of scope.
- Workers are never asked for `/v1/responses`. A Responses request is tokenized, routed, admitted,
  retried and split between prefill and decode workers exactly like the same conversation sent to
  `/v1/chat/completions`, and takes the same model names.
- The router keeps no state. A request that depends on some (an earlier response, a conversation, a
  stored prompt or item, background mode), or that asks for logprobs, gets a `400` before any worker
  is contacted. The router refuses nothing else that the engine would accept.
- Errors come in OpenAI's `{"error": {...}}` envelope with the error type OpenAI uses for the status.
  An engine's `4xx` keeps its status, message, `param` and `code`. A `5xx` never shows engine
  internals, and a buffered reply that breaks off is a `502`.
- Streams hold up in production. Each event goes out as soon as the engine would send it, given what
  the worker has sent so far, and the work it takes does not grow with the length of the response,
  whatever kind of output it carries. A slow client slows its worker down instead of filling the
  router's memory, and a client that leaves frees its worker. When a worker dies mid-stream, the
  response fails once: nothing is retried, repeated or torn.
- Every other route, including those under `/v1/responses/`, behaves as before.

The hidden tests start the built router with mock workers on localhost and check it over HTTP, like
the proxy tests in `sgl-router/tests/`.
