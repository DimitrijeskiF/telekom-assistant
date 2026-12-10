"""LLMProvider for Ollama, through its OpenAI-compatible API (/v1) and the official openai SDK."""

from collections.abc import Sequence
from time import perf_counter
from typing import Any

import httpx2
import openai
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel

from ai_service.llm.provider import LLMError
from ai_service.llm.structured import complete_structured
from ai_service.llm.types import ChatResult, Message, ToolCall, ToolSpec, Usage

# Ollama ignores the API key, but the openai SDK refuses to start without one.
_UNUSED_API_KEY = "ollama"
# Classification and extraction want the most likely answer every time, not variety.
_STRUCTURED_TEMPERATURE = 0.0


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
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        return self._complete(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)

    def chat_structured[ModelT: BaseModel](
        self,
        messages: Sequence[Message],
        response_model: type[ModelT],
        *,
        max_tokens: int | None = None,
    ) -> ModelT:
        # Ollama turns the JSON schema into a grammar and, at every step of generation, only lets
        # the model pick tokens the grammar allows: the reply is always JSON with the schema's keys
        # and enum values. Not every keyword is enforced (a number's minimum/maximum is not), so
        # complete_structured still validates.
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "schema": response_model.model_json_schema(),
            },
        }

        def complete(conversation: Sequence[Message]) -> str:
            result = self._complete(
                conversation,
                temperature=_STRUCTURED_TEMPERATURE,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            return result.content

        return complete_structured(complete, messages, response_model)

    def _complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        start = perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[_to_openai(m) for m in messages],
                temperature=temperature,
                # omit, not None: None would send "max_tokens": null instead of leaving it out.
                max_tokens=openai.omit if max_tokens is None else max_tokens,
                response_format=openai.omit if response_format is None else response_format,
                tools=[_tool_to_openai(t) for t in tools] if tools else openai.omit,
            )
        except openai.OpenAIError as exc:
            raise LLMError(f"Ollama call failed: {exc}") from exc
        latency_ms = (perf_counter() - start) * 1000

        message = response.choices[0].message
        usage = response.usage
        return ChatResult(
            # content is None when the reply is only tool calls.
            content=message.content or "",
            model=response.model,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
            latency_ms=latency_ms,
            # The SDK's union also has "custom" (free-text) tool calls; we only offer functions.
            tool_calls=tuple(
                ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in message.tool_calls or ()
                if isinstance(call, ChatCompletionMessageFunctionToolCall)
            ),
        )


def _to_openai(message: Message) -> dict[str, Any]:
    """A Message in the OpenAI chat format. A tool result names the call it answers, and an
    assistant reply that made calls repeats them, so each result can be paired with its call."""
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in message.tool_calls
            ],
        }
    return {"role": message.role, "content": message.content}


def _tool_to_openai(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }
