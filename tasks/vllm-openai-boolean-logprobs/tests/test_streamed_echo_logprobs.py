import json
from types import SimpleNamespace

import pytest

from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.logprobs import Logprob


def _output(text, token_ids, logprobs, finish_reason=None):
    return SimpleNamespace(
        index=0,
        text=text,
        token_ids=token_ids,
        logprobs=logprobs,
        finish_reason=finish_reason,
        stop_reason=None,
        routed_experts=None,
        spec_decode_metrics=None,
    )


def _result(prompt_logprobs, output):
    return SimpleNamespace(
        prompt_token_ids=[11, 12, 13],
        prompt_logprobs=prompt_logprobs,
        prompt="ABC",
        outputs=[output],
        num_cached_tokens=0,
        metrics=None,
        kv_transfer_params=None,
        ec_transfer_params=None,
    )


def _lp(token_id, text, value):
    return {token_id: Logprob(logprob=value, decoded_token=text)}


async def _stream(results):
    for result in results:
        yield 0, result


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_only,multi_token", [(False, False), (False, True), (True, False)])
async def test_streamed_echo_collects_chunked_prompt_logprobs(prompt_only, multi_token):
    request = CompletionRequest.model_validate(
        {
            "model": "example",
            "prompt": "ABC",
            "stream": True,
            "echo": True,
            "logprobs": 1,
            "max_tokens": 0 if prompt_only else (3 if multi_token else 2),
            "stream_options": {"include_usage": True},
        }
    )
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.return_tokens_as_token_ids = False
    serving.enable_force_include_usage = False
    serving.enable_prompt_tokens_details = False
    serving.enable_per_request_metrics = False
    serving.system_fingerprint = None

    results = [
        _result([None, _lp(12, "B", -0.2)], _output("", [], [])),
        _result(
            [_lp(13, "C", -0.3)],
            _output(
                "" if prompt_only else ("DE" if multi_token else "D"),
                [14, 15] if multi_token else [14],
                [_lp(14, "D", -0.4), _lp(15, "E", -0.5)]
                if multi_token
                else [_lp(14, "D", -0.4)],
                "length" if prompt_only else None,
            ),
        ),
    ]
    if not prompt_only:
        results.append(
            _result(
                None,
                _output(
                    "F" if multi_token else "E",
                    [16] if multi_token else [15],
                    [_lp(16, "F", -0.6)] if multi_token else [_lp(15, "E", -0.5)],
                    "length",
                ),
            )
        )

    tokenizer = SimpleNamespace(decode=lambda token_id: {11: "A", 12: "B", 13: "C"}[token_id])
    events = [
        json.loads(event[6:].strip())
        async for event in serving.completion_stream_generator(
            request,
            [SimpleNamespace()],
            _stream(results),
            "request-id",
            1,
            "example",
            1,
            tokenizer,
            RequestResponseMetadata(request_id="request-id"),
        )
        if event.startswith("data: {")
    ]
    choices = [event["choices"][0] for event in events if event.get("choices")]
    assert len(choices) == (1 if prompt_only else 2)
    assert [choice["text"] for choice in choices] == (
        ["ABC"] if prompt_only else (["ABCDE", "F"] if multi_token else ["ABCD", "E"])
    )
    assert [token for choice in choices for token in choice["logprobs"]["tokens"]] == (
        ["A", "B", "C"]
        if prompt_only
        else (["A", "B", "C", "D", "E", "F"] if multi_token else ["A", "B", "C", "D", "E"])
    )
    assert [offset for choice in choices for offset in choice["logprobs"]["text_offset"]] == (
        [0, 1, 2] if prompt_only else ([0, 1, 2, 3, 4, 5] if multi_token else [0, 1, 2, 3, 4])
    )
    assert [value for choice in choices for value in choice["logprobs"]["token_logprobs"]] == (
        [None, -0.2, -0.3]
        if prompt_only
        else ([None, -0.2, -0.3, -0.4, -0.5, -0.6] if multi_token else [None, -0.2, -0.3, -0.4, -0.5])
    )
    assert [event["usage"]["completion_tokens"] for event in events if event.get("usage")] == [
        0 if prompt_only else (3 if multi_token else 2)
    ]


def test_prompt_only_nonstream_usage_matches_visible_output():
    request = CompletionRequest.model_validate(
        {"model": "example", "prompt": "ABC", "echo": True, "logprobs": 1, "max_tokens": 0}
    )
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.return_tokens_as_token_ids = False
    serving.enable_prompt_tokens_details = False
    serving.enable_per_request_metrics = False
    serving.system_fingerprint = None
    result = _result(
        [None, _lp(12, "B", -0.2), _lp(13, "C", -0.3)],
        _output("", [14], [_lp(14, "D", -0.4)], "length"),
    )
    metadata = RequestResponseMetadata(request_id="request-id")
    tokenizer = SimpleNamespace(decode=lambda token_id: {11: "A", 12: "B", 13: "C"}[token_id])
    response = serving.request_output_to_completion_response(
        [result], request, "request-id", 1, "example", tokenizer, metadata
    )
    assert response.choices[0].text == "ABC"
    assert response.choices[0].logprobs.tokens == ["A", "B", "C"]
    assert response.usage.completion_tokens == 0
    assert metadata.final_usage_info.completion_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("echo,logprobs", [(False, 1), (True, None)])
async def test_other_streaming_modes_keep_their_tokens(echo, logprobs):
    request = CompletionRequest.model_validate(
        {
            "model": "example",
            "prompt": "ABC",
            "stream": True,
            "echo": echo,
            "logprobs": logprobs,
            "max_tokens": 2,
        }
    )
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.return_tokens_as_token_ids = False
    serving.enable_force_include_usage = False
    serving.enable_prompt_tokens_details = False
    serving.enable_per_request_metrics = False
    serving.system_fingerprint = None
    results = [
        _result(None, _output("", [], [])),
        _result(None, _output("D", [14], [_lp(14, "D", -0.4)] if logprobs else None)),
        _result(None, _output("E", [15], [_lp(15, "E", -0.5)] if logprobs else None, "length")),
    ]
    tokenizer = SimpleNamespace(decode=lambda token_id: {11: "A", 12: "B", 13: "C"}[token_id])
    events = [
        json.loads(event[6:].strip())
        async for event in serving.completion_stream_generator(
            request,
            [SimpleNamespace()],
            _stream(results),
            "request-id",
            1,
            "example",
            1,
            tokenizer,
            RequestResponseMetadata(request_id="request-id"),
        )
        if event.startswith("data: {")
    ]
    choices = [event["choices"][0] for event in events if event.get("choices")]
    assert "".join(choice["text"] for choice in choices) == ("ABCDE" if echo else "DE")
    if logprobs:
        assert [token for choice in choices for token in choice["logprobs"]["tokens"]] == ["D", "E"]
    else:
        assert all(choice["logprobs"] is None for choice in choices)
