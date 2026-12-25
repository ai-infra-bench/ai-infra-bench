from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from vllm.entrypoints.openai.chat_completion.api_router import (
    attach_router as attach_chat_router,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.api_router import (
    attach_router as attach_completion_router,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.api_router import (
    attach_router as attach_responses_router,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.exceptions import VLLMValidationError


COMPLETION_PAYLOAD = {"model": "example", "prompt": "Hello"}
CHAT_PAYLOAD = {
    "model": "example",
    "messages": [{"role": "user", "content": "Hello"}],
}

REQUESTS = (
    (CompletionRequest, COMPLETION_PAYLOAD, "logprobs"),
    (CompletionRequest, COMPLETION_PAYLOAD, "prompt_logprobs"),
    (ChatCompletionRequest, CHAT_PAYLOAD, "prompt_logprobs"),
    (ChatCompletionRequest, CHAT_PAYLOAD, "top_logprobs"),
    (ResponsesRequest, {"model": "example", "input": "Hello"}, "top_logprobs"),
)

PATHS = {
    CompletionRequest: "/v1/completions",
    ChatCompletionRequest: "/v1/chat/completions",
    ResponsesRequest: "/v1/responses",
}


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.state.args = SimpleNamespace(log_error_stack=False)
    attach_completion_router(app)
    attach_chat_router(app)
    attach_responses_router(app)
    init_exception_handler(app)
    # Invalid bodies must be rejected before any serving handler is needed.
    app.state.openai_serving_completion = None
    app.state.openai_serving_chat = None
    app.state.openai_serving_responses = None
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.mark.parametrize("model,payload,field", REQUESTS)
@pytest.mark.parametrize("value", (False, True))
def test_boolean_count_is_client_error(model, payload, field, value):
    with pytest.raises(VLLMValidationError) as raised:
        model.model_validate({**payload, field: value})
    assert raised.value.parameter == field


@pytest.mark.parametrize("model,payload,field", REQUESTS)
@pytest.mark.parametrize("value", (False, True))
def test_boolean_count_returns_http_bad_request(client, model, payload, field, value):
    response = client.post(PATHS[model], json={**payload, field: value})
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["code"] == 400
    assert error["param"] == field
    assert field in error["message"]


@pytest.mark.parametrize("model,payload,field", REQUESTS)
def test_other_invalid_count_returns_http_bad_request(client, model, payload, field):
    response = client.post(PATHS[model], json={**payload, field: "invalid"})
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["code"] == 400
    assert field in (error.get("param") or ""), error
    assert field in error["message"]


@pytest.mark.parametrize("model,payload,field", REQUESTS)
@pytest.mark.parametrize("value", (None, 0))
def test_nullable_and_zero_counts_remain_valid(model, payload, field, value):
    request = model.model_validate({**payload, field: value})
    assert getattr(request, field) == (0 if field == "top_logprobs" and value is None else value)


@pytest.mark.parametrize("model,payload,field", REQUESTS)
def test_omitted_count_retains_its_default(model, payload, field):
    request = model.model_validate(payload)
    assert getattr(request, field) == (0 if field == "top_logprobs" else None)


@pytest.mark.parametrize("model,payload,field", REQUESTS)
def test_positive_integer_counts_remain_valid(model, payload, field):
    if model is ChatCompletionRequest and field == "top_logprobs":
        payload = {**payload, "logprobs": True}
    request = model.model_validate({**payload, field: 1})
    assert getattr(request, field) == 1


@pytest.mark.parametrize("model,payload,field", REQUESTS[:-1])
def test_minus_one_counts_remain_valid(model, payload, field):
    if model is ChatCompletionRequest and field == "top_logprobs":
        payload = {**payload, "logprobs": True}
    request = model.model_validate({**payload, field: -1})
    assert getattr(request, field) == -1


@pytest.mark.parametrize("value", (False, True))
def test_chat_logprobs_remains_a_boolean_switch(value):
    request = ChatCompletionRequest.model_validate(
        {"model": "example", "messages": [{"role": "user", "content": "Hello"}], "logprobs": value}
    )
    assert request.logprobs is value


REGRESSION_CASES = (
    (CompletionRequest, {**COMPLETION_PAYLOAD, "logprobs": -2}, "logprobs"),
    (
        CompletionRequest,
        {**COMPLETION_PAYLOAD, "prompt_logprobs": -2},
        "prompt_logprobs",
    ),
    (
        CompletionRequest,
        {**COMPLETION_PAYLOAD, "prompt_logprobs": 1, "stream": True},
        "prompt_logprobs",
    ),
    (
        CompletionRequest,
        {**COMPLETION_PAYLOAD, "prompt_logprobs": -1, "stream": True},
        "prompt_logprobs",
    ),
    (
        CompletionRequest,
        {**COMPLETION_PAYLOAD, "logprob_token_ids": [1]},
        "logprob_token_ids",
    ),
    (
        CompletionRequest,
        {**COMPLETION_PAYLOAD, "logprob_token_ids": [1], "use_beam_search": True},
        "logprob_token_ids",
    ),
    (
        CompletionRequest,
        {**COMPLETION_PAYLOAD, "use_beam_search": True, "echo": True, "logprobs": 1},
        "echo",
    ),
    (
        CompletionRequest,
        {
            **COMPLETION_PAYLOAD,
            "logprob_token_ids": [1],
            "logprobs": 1,
            "echo": True,
            "max_tokens": 0,
        },
        "logprob_token_ids",
    ),
    (ChatCompletionRequest, {**CHAT_PAYLOAD, "prompt_logprobs": -2}, "prompt_logprobs"),
    (ChatCompletionRequest, {**CHAT_PAYLOAD, "top_logprobs": -2}, "top_logprobs"),
    (
        ChatCompletionRequest,
        {**CHAT_PAYLOAD, "prompt_logprobs": 1, "stream": True},
        "prompt_logprobs",
    ),
    (
        ChatCompletionRequest,
        {**CHAT_PAYLOAD, "prompt_logprobs": -1, "stream": True},
        "prompt_logprobs",
    ),
    (ChatCompletionRequest, {**CHAT_PAYLOAD, "top_logprobs": 1}, "top_logprobs"),
    (ChatCompletionRequest, {**CHAT_PAYLOAD, "top_logprobs": -1}, "top_logprobs"),
    (
        ChatCompletionRequest,
        {**CHAT_PAYLOAD, "logprob_token_ids": [1]},
        "logprob_token_ids",
    ),
    (
        ChatCompletionRequest,
        {**CHAT_PAYLOAD, "logprob_token_ids": [1], "use_beam_search": True, "logprobs": True},
        "logprob_token_ids",
    ),
)


@pytest.mark.parametrize("model,payload,field", REGRESSION_CASES)
def test_existing_range_and_cross_field_checks(model, payload, field):
    with pytest.raises(VLLMValidationError) as raised:
        model.model_validate(payload)
    assert raised.value.parameter == field


@pytest.mark.parametrize("model,payload,field", REGRESSION_CASES)
def test_existing_range_and_cross_field_http_errors(client, model, payload, field):
    response = client.post(PATHS[model], json=payload)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == field


@pytest.mark.parametrize("value", ("false", 1.5))
def test_existing_invalid_types_remain_rejected(value):
    with pytest.raises((VLLMValidationError, ValidationError)):
        CompletionRequest.model_validate({"model": "example", "prompt": "Hello", "logprobs": value})
