OpenAI-compatible requests currently accept JSON booleans in fields that specify a number of log probabilities. For example, a completions request with `"logprobs": false` succeeds and returns log probabilities, even though the client supplied a value of the wrong type.

Make the integer-count logprob fields reject both `true` and `false` as invalid request values across `/v1/completions`, `/v1/chat/completions`, and `/v1/responses`. An invalid value should produce the same client-facing bad-request response as other invalid values for that field, including the field name. This applies to `logprobs` and `prompt_logprobs` in completions, `prompt_logprobs` and `top_logprobs` in chat completions, and `top_logprobs` in responses.

Preserve the boolean `logprobs` switch in chat completions: `true` and `false` are valid for that switch. Preserve existing behavior for omitted and null count fields, valid integer counts, and existing range and cross-field checks.
