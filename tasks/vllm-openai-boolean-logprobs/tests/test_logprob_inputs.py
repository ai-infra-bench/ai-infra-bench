import pytest
from pydantic import ValidationError

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError


REQUESTS = (
    (CompletionRequest, {"model": "example", "prompt": "Hello"}, "logprobs"),
    (CompletionRequest, {"model": "example", "prompt": "Hello"}, "prompt_logprobs"),
    (
        ChatCompletionRequest,
        {"model": "example", "messages": [{"role": "user", "content": "Hello"}]},
        "prompt_logprobs",
    ),
    (
        ChatCompletionRequest,
        {"model": "example", "messages": [{"role": "user", "content": "Hello"}]},
        "top_logprobs",
    ),
    (ResponsesRequest, {"model": "example", "input": "Hello"}, "top_logprobs"),
)


@pytest.mark.parametrize("model,payload,field", REQUESTS)
@pytest.mark.parametrize("value", (False, True))
def test_boolean_count_is_client_error(model, payload, field, value):
    with pytest.raises(VLLMValidationError) as raised:
        model.model_validate({**payload, field: value})
    assert raised.value.parameter == field


@pytest.mark.parametrize("model,payload,field", REQUESTS)
@pytest.mark.parametrize("value", (None, 0))
def test_nullable_and_zero_counts_remain_valid(model, payload, field, value):
    request = model.model_validate({**payload, field: value})
    assert getattr(request, field) == (0 if field == "top_logprobs" and value is None else value)


@pytest.mark.parametrize("model,payload,field", REQUESTS)
def test_positive_integer_counts_remain_valid(model, payload, field):
    if model is ChatCompletionRequest and field == "top_logprobs":
        payload = {**payload, "logprobs": True}
    request = model.model_validate({**payload, field: 1})
    assert getattr(request, field) == 1


@pytest.mark.parametrize("value", (False, True))
def test_chat_logprobs_remains_a_boolean_switch(value):
    request = ChatCompletionRequest.model_validate(
        {"model": "example", "messages": [{"role": "user", "content": "Hello"}], "logprobs": value}
    )
    assert request.logprobs is value


@pytest.mark.parametrize("value", ("false", 1.5))
def test_existing_invalid_types_remain_rejected(value):
    with pytest.raises((VLLMValidationError, ValidationError)):
        CompletionRequest.model_validate({"model": "example", "prompt": "Hello", "logprobs": value})
