# Serve the OpenAI Responses API in sgl-router

`sgl-router` (in `sgl-router/`) answers `POST /v1/responses` with `501 unsupported_endpoint`, so
clients built on the OpenAI Responses API, such as the `openai` SDK's `responses.create` (streaming
or not) and Codex, cannot go through the router. Serve the stateless Responses API on
`/v1/responses`.

- **Over the chat route.** Serve it the way `/v1/messages` is served: convert each Responses
  request into a chat-completions request at ingress and pass it to the existing chat handler, so
  it is routed exactly like `/v1/chat/completions` (tokenization, cache-aware routing, admission,
  retries, PD). Then convert the reply back, buffered or streamed.
- **The engine is the reference.** The engine's own `/v1/responses`, as implemented in Python
  (`python/sglang/srt/entrypoints/openai/serving_responses.py` and its helpers), defines the
  behavior; other ports of it in this repository are not the reference. For the same request and the
  same model output, a client must get the same result through the router as from the engine. That
  covers what reaches the model: instructions, developer and other message items, images, replayed
  reasoning (including what `store: false` clients such as Codex replay), function and custom tool
  calls and their outputs, function and custom tools and every `tool_choice` form, `text.format`,
  `reasoning`, the sampling options and SGLang's chat extensions. It also covers what comes back:
  output items and their statuses, usage, errors, and the stream events in order.
- **Stateless.** Answer `400` with an OpenAI error of type `invalid_request_error`, without
  contacting any worker, for each of these: `previous_response_id`, `conversation`,
  `background: true`, a stored `prompt` template, `item_reference` items, `top_logprobs`, an
  `include` value the API does not define, `include: ["message.output_text.logprobs"]`, and an empty
  `input`. The stored-response routes under `/v1/responses/` answer `501`, like other unsupported
  endpoints.
- **Errors.** Apart from the refusals above, the router validates nothing itself: every other
  request reaches the engine. Every error uses the OpenAI `{"error": {...}}` envelope with the
  OpenAI error `type` for its status (`invalid_request_error` for a `4xx`). A forwarded engine `4xx`
  keeps its status, message, `param` and `code`. A `5xx` message is replaced by a generic one, so
  engine internals do not leak. A reply that the engine cuts off mid-body becomes a `502` with type
  `server_error`.
- **Endings.** A generation cut off by `max_output_tokens` ends `incomplete`, with
  `incomplete_details.reason` set to `"max_output_tokens"`. An engine abort, or a stream that ends
  before the generation finishes, ends `failed`. Item statuses follow the engine.
- Every response object carries `usage` (all zeros when the engine reports none). Identifiers
  that the engine would mint itself, such as response, item and call IDs, are the router's to
  choose.
- Keep every other route unchanged.

The router's own tests live in `sgl-router/tests/`. The proxy tests start mock workers on
localhost, and the hidden tests exercise `/v1/responses` the same way.
