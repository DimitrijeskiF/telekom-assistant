"""LLMProvider for Ollama, through its OpenAI-compatible API (/v1) and the official openai SDK."""

from collections.abc import Sequence
from time import perf_counter

import httpx2
import openai

from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message, Usage

# Ollama ignores the API key, but the openai SDK refuses to start without one.
_UNUSED_API_KEY = "ollama"


class OllamaProvider:
    def __init__(
        self, base_url: str, model: str, *, http_client: httpx2.Client | None = None
    ) -> None:
        """`base_url` is the Ollama server (OLLAMA_BASE_URL), without /v1. `http_client` lets
        tests plug in a fake transport; by default the SDK builds its own client."""
        self._model = model
        self._client = openai.OpenAI(
            base_url=f"{base_url.rstrip('/')}/v1",
            api_key=_UNUSED_API_KEY,
            http_client=http_client,
        )

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResult:
        start = perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=temperature,
                # omit, not None: None would send "max_tokens": null instead of leaving it out.
                max_tokens=openai.omit if max_tokens is None else max_tokens,
            )
        except openai.OpenAIError as exc:
            raise LLMError(f"Ollama call failed: {exc}") from exc
        latency_ms = (perf_counter() - start) * 1000

        usage = response.usage
        return ChatResult(
            # content is None only for tool calls, which this provider does not request yet.
            content=response.choices[0].message.content or "",
            model=response.model,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
            latency_ms=latency_ms,
        )
