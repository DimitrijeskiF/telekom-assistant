"""OllamaProvider against a fake HTTP layer: httpx2.MockTransport stands in for Ollama, so the real
openai SDK builds the request and parses the response, streamed or not, and raises its real errors.
Retries record their delays instead of sleeping. The tests marked `integration` call the real
Ollama and run with `make test-integration`."""

import json
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from ai_service.config import Settings, get_provider
from ai_service.llm import ollama
from ai_service.llm.budget import estimate_usage
from ai_service.llm.ollama import OllamaProvider
from ai_service.llm.provider import LLMError, StructuredOutputError, TransientLLMError
from ai_service.llm.retry import RetryPolicy
from ai_service.llm.types import ChatResult, Message, ToolCall, ToolSpec, Usage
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
    """Records every request and answers them with `responses` in order, repeating the last. An
    exception in `responses` is raised instead, as the transport would (connection refused, read
    timeout). The provider's retries append their delays to `sleeps` instead of sleeping."""

    def __init__(self, *responses: httpx2.Response | httpx2.TransportError) -> None:
        self.responses = responses
        self.requests: list[httpx2.Request] = []
        self.sleeps: list[float] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        response = self.responses[min(len(self.requests), len(self.responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response

    def provider(self, base_url: str = "http://ollama.test", **options: float) -> OllamaProvider:
        client = httpx2.Client(transport=httpx2.MockTransport(self.handle))
        # rand 0.5: every wait is half its ceiling, 0.25 s before the 2nd attempt, 0.5 s before
        # the 3rd.
        retry = RetryPolicy(sleep=self.sleeps.append, rand=lambda: 0.5)
        return OllamaProvider(base_url, "llama3.1:8b", retry=retry, http_client=client, **options)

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
    error = {"error": {"message": 'model "nope" not found, try pulling it first'}}
    fake = FakeOllama(httpx2.Response(404, json=error))

    with pytest.raises(LLMError, match="not found"):
        fake.provider().chat(MESSAGES)


# --- retry and timeouts ---

ERROR = {"error": {"message": "server busy"}}


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.Response(429, json=ERROR),
        httpx2.Response(500, json=ERROR),
        httpx2.Response(503, json=ERROR),
        httpx2.ConnectError("connection refused"),
        httpx2.ReadTimeout("timed out"),
    ],
    ids=["429", "500", "503", "connect-error", "read-timeout"],
)
def test_transient_failure_is_retried_then_succeeds(
    failure: httpx2.Response | httpx2.TransportError,
) -> None:
    fake = FakeOllama(failure, httpx2.Response(200, json=completion("Back again.")))

    result = fake.provider().chat(MESSAGES)

    assert result.content == "Back again."
    assert len(fake.requests) == 2
    assert fake.sleeps == [0.25]


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_a_rejected_request_fails_at_once(status: int) -> None:
    fake = FakeOllama(httpx2.Response(status, json=ERROR))

    with pytest.raises(LLMError) as excinfo:
        fake.provider().chat(MESSAGES)

    assert not isinstance(excinfo.value, TransientLLMError)
    assert len(fake.requests) == 1
    assert fake.sleeps == []


def test_gives_up_after_three_attempts_and_the_sdk_does_not_retry_on_its_own() -> None:
    fake = FakeOllama(httpx2.Response(503, json=ERROR))

    with pytest.raises(TransientLLMError, match="server busy"):
        fake.provider().chat(MESSAGES)

    assert len(fake.requests) == 3  # with the SDK's own 2 retries per attempt it would be 9
    assert fake.sleeps == [0.25, 0.5]


def test_structured_calls_are_retried_too() -> None:
    fake = FakeOllama(
        httpx2.Response(503, json=ERROR),
        httpx2.Response(200, json=completion('{"name": "Rex", "age": 3}')),
    )

    assert fake.provider().chat_structured(MESSAGES, Pet) == Pet(name="Rex", age=3)
    assert fake.sleeps == [0.25]


def test_sends_explicit_connect_and_read_timeouts() -> None:
    fake = FakeOllama(httpx2.Response(200, json=completion()))

    fake.provider(connect_timeout_s=3.0, read_timeout_s=30.0).chat(MESSAGES)

    assert fake.requests[-1].extensions["timeout"] == {
        "connect": 3.0,
        "read": 30.0,
        "write": 30.0,
        "pool": 30.0,
    }


# --- stream ---


def chunk(
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """One chat.completion.chunk as Ollama streams it."""
    delta: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        delta["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1764770000,
        "model": "llama3.1:8b",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def usage_chunk() -> dict[str, Any]:
    """The extra last chunk that stream_options.include_usage asks for: no choices, only usage."""
    return {**chunk(), "choices": [], "usage": USAGE}


def sse(*chunks: dict[str, Any], done: bool = True) -> bytes:
    """A server-sent events body. `done` ends it with [DONE], as a finished stream does."""
    events = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (events + ("data: [DONE]\n\n" if done else "")).encode()


def streamed(*chunks: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse(*chunks))


class DropsAfter(httpx2.SyncByteStream):
    """A response body that sends `first` and then loses the connection."""

    def __init__(self, first: bytes) -> None:
        self._first = first

    def __iter__(self) -> Iterator[bytes]:
        yield self._first
        raise httpx2.ReadError("connection reset by peer")


def test_stream_yields_text_chunks_then_the_result_with_the_server_usage() -> None:
    fake = FakeOllama(
        streamed(
            chunk("Roaming "),
            chunk("is included."),
            chunk("", finish_reason="stop"),
            usage_chunk(),
        )
    )

    *chunks, result = fake.provider().stream(MESSAGES, temperature=0.7, max_tokens=64)

    assert chunks == ["Roaming ", "is included."]  # the empty last delta is not yielded
    assert isinstance(result, ChatResult)
    assert result.content == "Roaming is included."
    assert result.model == "llama3.1:8b"
    assert result.usage == Usage(input_tokens=42, output_tokens=7)  # the server's, not estimated
    assert result.tool_calls == ()
    body = fake.sent_body()
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"] == [{"role": m.role, "content": m.content} for m in MESSAGES]
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 64


def test_stream_without_a_usage_chunk_estimates_usage_and_says_so() -> None:
    fake = FakeOllama(streamed(chunk("Hello!"), chunk("", finish_reason="stop")))

    *_, result = fake.provider().stream(MESSAGES)

    assert isinstance(result, ChatResult)
    assert result.usage == estimate_usage(MESSAGES, (), "Hello!", ())
    assert result.usage.estimated


def test_stream_puts_together_a_tool_call_split_over_deltas() -> None:
    # The OpenAI format: id and name in the first delta, the arguments spread over several.
    first = {
        "index": 0,
        "id": CALL.id,
        "type": "function",
        "function": {"name": CALL.name, "arguments": '{"period":'},
    }
    rest = {"index": 0, "function": {"arguments": '"2026-11"}'}}
    fake = FakeOllama(
        streamed(
            chunk(tool_calls=[first]),
            chunk(tool_calls=[rest]),
            chunk(finish_reason="tool_calls"),
            usage_chunk(),
        )
    )

    events = list(fake.provider().stream(MESSAGES, tools=[GET_BILL]))

    assert len(events) == 1  # no text, only the result
    result = events[0]
    assert isinstance(result, ChatResult)
    assert result.content == ""
    assert result.tool_calls == (CALL,)
    assert fake.sent_body()["tools"][0]["function"]["name"] == "get_bill"


def test_stream_retries_a_failure_before_the_first_chunk() -> None:
    fake = FakeOllama(httpx2.Response(503, json=ERROR), streamed(chunk("Hi"), usage_chunk()))

    *chunks, _ = fake.provider().stream(MESSAGES)

    assert chunks == ["Hi"]
    assert len(fake.requests) == 2
    assert fake.sleeps == [0.25]


def test_stream_does_not_retry_once_a_chunk_was_yielded() -> None:
    first_event = sse(chunk("Hel"), done=False)
    dropped = httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, stream=DropsAfter(first_event)
    )
    fake = FakeOllama(dropped, streamed(chunk("Hello"), usage_chunk()))
    events = fake.provider().stream(MESSAGES)

    assert next(events) == "Hel"
    with pytest.raises(TransientLLMError):
        next(events)

    assert len(fake.requests) == 1  # "Hello" was never asked for
    assert fake.sleeps == []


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
def test_real_ollama_stream_round_trip() -> None:
    settings = Settings()

    *chunks, result = get_provider(settings).stream(
        [Message(role="user", content="Reply with one word: pong")], temperature=0, max_tokens=10
    )

    assert chunks
    assert isinstance(result, ChatResult)
    assert result.content == "".join(str(c) for c in chunks)
    assert not result.usage.estimated  # Ollama honours stream_options.include_usage
    assert 0 < result.usage.output_tokens <= 10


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
