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
from ai_service.llm.provider import LLMError
from ai_service.llm.types import Message, Usage

MESSAGES = [
    Message(role="system", content="Be brief."),
    Message(role="user", content="What does roaming cost?"),
    Message(role="assistant", content="It depends on the plan."),
    Message(role="user", content="On Smart 20?"),
]


USAGE = {"prompt_tokens": 42, "completion_tokens": 7, "total_tokens": 49}


def completion(
    content: str | None = "Hello!", usage: dict[str, int] | None = USAGE
) -> dict[str, Any]:
    """A /v1/chat/completions response body as Ollama returns it."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1764770000,
        "model": "llama3.1:8b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


class FakeOllama:
    """Records every request and answers each one with the same response."""

    def __init__(self, response: httpx2.Response) -> None:
        self.response = response
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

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
