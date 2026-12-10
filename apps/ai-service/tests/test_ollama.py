"""OllamaProvider against a fake HTTP layer: httpx2.MockTransport stands in for Ollama, so the real
openai SDK builds the request and parses the response. The test marked `integration` calls the
real Ollama and runs with `make test-integration`."""

import json
from typing import Any

import httpx2
import pytest
from ai_service.config import Settings, get_provider
from ai_service.llm import ollama
from ai_service.llm.ollama import OllamaProvider
from ai_service.llm.provider import LLMError, StructuredOutputError
from ai_service.llm.types import Message, ToolCall, ToolSpec, Usage
from ai_service.router.schema import RouteDecision
from pydantic import BaseModel, Field

MESSAGES = [
    Message(role="system", content="Be brief."),
    Message(role="user", content="What does roaming cost?"),
    Message(role="assistant", content="It depends on the plan."),
    Message(role="user", content="On Smart 20?"),
]


USAGE = {"prompt_tokens": 42, "completion_tokens": 7, "total_tokens": 49}


def completion(
    content: str | None = "Hello!",
    usage: dict[str, int] | None = USAGE,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A /v1/chat/completions response body as Ollama returns it."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1764770000,
        "model": "llama3.1:8b",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": usage,
    }


GET_BILL = ToolSpec(
    name="get_bill",
    description="Get the bill.",
    parameters={"type": "object", "properties": {"period": {"type": "string"}}},
)
CALL = ToolCall(id="call_abc", name="get_bill", arguments='{"period":"2026-11"}')


class FakeOllama:
    """Records every request and answers them with `responses` in order, repeating the last."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = responses
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.responses[min(len(self.requests), len(self.responses)) - 1]

    def provider(self, base_url: str = "http://ollama.test") -> OllamaProvider:
        client = httpx2.Client(transport=httpx2.MockTransport(self.handle))
        return OllamaProvider(base_url, "llama3.1:8b", http_client=client)

    def sent_body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def test_maps_content_model_and_usage() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion("Roaming is included.")))

    result = fake.provider().chat(MESSAGES)

    assert result.content == "Roaming is included."
    assert result.model == "llama3.1:8b"
    assert result.usage == Usage(input_tokens=42, output_tokens=7)


@pytest.mark.parametrize("base_url", ["http://ollama.test", "http://ollama.test/"])
def test_sends_all_messages_and_options_to_v1(base_url: str) -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))

    fake.provider(base_url).chat(MESSAGES, temperature=0.7, max_tokens=64)

    request = fake.requests[-1]
    assert request.method == "POST"
    assert str(request.url) == "http://ollama.test/v1/chat/completions"
    body = fake.sent_body()
    assert body["model"] == "llama3.1:8b"
    assert body["messages"] == [{"role": m.role, "content": m.content} for m in MESSAGES]
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 64


def test_default_temperature_and_no_max_tokens() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))

    fake.provider().chat(MESSAGES)

    body = fake.sent_body()
    assert body["temperature"] == 0.2
    assert "max_tokens" not in body  # left to the server, not sent as null
    assert "response_format" not in body  # plain chat is free text
    assert "tools" not in body


# --- tools ---


def test_sends_tools_in_the_openai_function_format() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))

    fake.provider().chat(MESSAGES, tools=[GET_BILL])

    assert fake.sent_body()["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_bill",
                "description": "Get the bill.",
                "parameters": GET_BILL.parameters,
            },
        }
    ]


def test_an_empty_tool_list_sends_no_tools() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))

    fake.provider().chat(MESSAGES, tools=[])

    assert "tools" not in fake.sent_body()


def test_maps_tool_calls_from_a_reply_without_content() -> None:
    wire_call = {
        "id": CALL.id,
        "type": "function",
        "function": {"name": CALL.name, "arguments": CALL.arguments},
    }
    fake = FakeOllama(httpx2.Response(200, json=completion(None, tool_calls=[wire_call])))

    result = fake.provider().chat(MESSAGES, tools=[GET_BILL])

    assert result.content == ""
    assert result.tool_calls == (CALL,)


def test_sends_assistant_tool_calls_and_tool_results_back() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))
    conversation = [
        Message(role="user", content="My bill?"),
        Message(role="assistant", content="", tool_calls=(CALL,)),
        Message(role="tool", content='{"total_mkd": 1299}', tool_call_id=CALL.id),
    ]

    fake.provider().chat(conversation, tools=[GET_BILL])

    assert fake.sent_body()["messages"] == [
        {"role": "user", "content": "My bill?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "get_bill", "arguments": '{"period":"2026-11"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "content": '{"total_mkd": 1299}'},
    ]


def test_measures_latency_around_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))
    provider = fake.provider()
    # Patches only this module's clock; the SDK's own use of time is untouched.
    monkeypatch.setattr(ollama, "perf_counter", iter([10.0, 10.25]).__next__)

    result = provider.chat(MESSAGES)

    assert result.latency_ms == 250.0


def test_missing_usage_and_null_content_map_to_zero_and_empty() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion(None, usage=None)))

    result = fake.provider().chat(MESSAGES)

    assert result.content == ""
    assert result.usage == Usage(input_tokens=0, output_tokens=0)


def test_http_error_becomes_llm_error() -> None:
    # 404 is not retried by the SDK, so this fails fast.
    error = {"error": {"message": 'model "nope" not found, try pulling it first'}}
    fake = FakeOllama(httpx2.Response(404, json=error))

    with pytest.raises(LLMError, match="not found"):
        fake.provider().chat(MESSAGES)


# --- chat_structured ---


class Pet(BaseModel):
    name: str
    age: int = Field(ge=0)


def test_structured_sends_the_json_schema_at_temperature_0() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion('{"name": "Rex", "age": 3}')))

    pet = fake.provider().chat_structured(MESSAGES, Pet, max_tokens=50)

    assert pet == Pet(name="Rex", age=3)
    body = fake.sent_body()
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Pet", "schema": Pet.model_json_schema()},
    }
    assert body["temperature"] == 0
    assert body["max_tokens"] == 50
    assert body["messages"] == [{"role": m.role, "content": m.content} for m in MESSAGES]


def test_structured_retries_once_over_the_wire_with_the_error() -> None:
    invalid = '{"name": "Rex", "age": -1}'
    fake = FakeOllama(
        httpx2.Response(200, json=completion(invalid)),
        httpx2.Response(200, json=completion('{"name": "Rex", "age": 3}')),
    )

    pet = fake.provider().chat_structured(MESSAGES, Pet)

    assert pet == Pet(name="Rex", age=3)
    assert len(fake.requests) == 2
    retry_messages = fake.sent_body()["messages"]
    assert retry_messages[-2] == {"role": "assistant", "content": invalid}
    assert "age: Input should be greater than or equal to 0" in retry_messages[-1]["content"]
    assert fake.sent_body()["response_format"]["json_schema"]["name"] == "Pet"  # still constrained


def test_structured_raises_after_two_invalid_replies() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion('{"name": "Rex"}')))

    with pytest.raises(StructuredOutputError) as excinfo:
        fake.provider().chat_structured(MESSAGES, Pet)

    assert excinfo.value.raw_outputs == ['{"name": "Rex"}', '{"name": "Rex"}']


@pytest.mark.integration
def test_real_ollama_structured_round_trip() -> None:
    # Only the shape is asserted: which intent an 8B model picks is make router-eval's job.
    settings = Settings()
    messages = [
        Message(role="system", content="Classify the customer message for a telecom. JSON only."),
        Message(role="user", content="Колку изнесува сметката овој месец?"),
    ]

    decision = get_provider(settings).chat_structured(messages, RouteDecision, max_tokens=256)

    assert isinstance(decision, RouteDecision)


@pytest.mark.integration
def test_real_ollama_round_trip() -> None:
    settings = Settings()

    result = get_provider(settings).chat(
        [Message(role="user", content="Reply with one word: pong")], temperature=0, max_tokens=10
    )

    assert result.content.strip()
    assert result.model == settings.llm_model
    assert result.usage.input_tokens > 0
    assert 0 < result.usage.output_tokens <= 10  # proves max_tokens reaches the server
    assert result.latency_ms > 0
