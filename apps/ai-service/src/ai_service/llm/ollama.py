"""LLMProvider for Ollama, through its OpenAI-compatible API (/v1) and the official openai SDK."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import httpx2
import openai
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
from pydantic import BaseModel

from ai_service.llm.budget import estimate_usage
from ai_service.llm.provider import LLMError, TransientLLMError
from ai_service.llm.retry import RetryPolicy
from ai_service.llm.structured import complete_structured
from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolCall, ToolSpec, Usage

# Ollama ignores the API key, but the openai SDK refuses to start without one.
_UNUSED_API_KEY = "ollama"
# Classification and extraction want the most likely answer every time, not variety.
_STRUCTURED_TEMPERATURE = 0.0
# Defaults when the caller passes none; get_provider passes LLM_CONNECT_TIMEOUT_S and
# LLM_READ_TIMEOUT_S from Settings.
DEFAULT_CONNECT_TIMEOUT_S = 5.0
DEFAULT_READ_TIMEOUT_S = 120.0


class OllamaProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
        retry: RetryPolicy | None = None,
        http_client: httpx2.Client | None = None,
    ) -> None:
        """`base_url` is the Ollama server (OLLAMA_BASE_URL), without /v1. `http_client` lets
        tests plug in a fake transport; by default the SDK builds its own client.

        `connect_timeout_s` bounds opening the connection. `read_timeout_s` bounds every wait for
        the next bytes of the response: for chat() that is the whole generation, since the server
        sends nothing before it is done; for stream() it is the longest pause between chunks, the
        first of which includes loading the model and reading the prompt."""
        self._model = model
        self._retry = retry if retry is not None else RetryPolicy()
        self._client = openai.OpenAI(
            base_url=f"{base_url.rstrip('/')}/v1",
            api_key=_UNUSED_API_KEY,
            # Retries are self._retry's job. The SDK's own (2 by default) would multiply the
            # attempts, retry other statuses, and sleep where tests cannot replace the sleep.
            max_retries=0,
            # Replaces the SDK default of 600 s; write and pool get the read value.
            timeout=httpx2.Timeout(read_timeout_s, connect=connect_timeout_s),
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

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        return self._retry.stream(
            lambda: self._stream_once(
                messages, temperature=temperature, max_tokens=max_tokens, tools=tools
            )
        )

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
        return self._retry.call(
            lambda: self._complete_once(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                tools=tools,
            )
        )

    def _complete_once(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        tools: Sequence[ToolSpec] | None,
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
            raise _to_llm_error(exc) from exc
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

    def _stream_once(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int | None,
        tools: Sequence[ToolSpec] | None,
    ) -> Iterator[StreamEvent]:
        """One streamed request. A generator: nothing is sent until the first next()."""
        start = perf_counter()
        text: list[str] = []
        calls: dict[int, _PartialToolCall] = {}
        model = self._model
        usage: Usage | None = None
        try:
            # `with` closes the HTTP response even when the caller stops iterating early.
            with self._client.chat.completions.create(
                model=self._model,
                messages=[_to_openai(m) for m in messages],
                temperature=temperature,
                max_tokens=openai.omit if max_tokens is None else max_tokens,
                tools=[_tool_to_openai(t) for t in tools] if tools else openai.omit,
                stream=True,
                # Without this, a stream carries no token counts. With it, the server sends one
                # more chunk at the end that has no choices, only usage.
                stream_options={"include_usage": True},
            ) as chunks:
                for chunk in chunks:
                    model = chunk.model
                    if chunk.usage is not None:
                        usage = Usage(
                            input_tokens=chunk.usage.prompt_tokens,
                            output_tokens=chunk.usage.completion_tokens,
                        )
                    for choice in chunk.choices:
                        delta = choice.delta
                        if delta.content:
                            text.append(delta.content)
                            yield delta.content
                        for call in delta.tool_calls or ():
                            calls.setdefault(call.index, _PartialToolCall()).add(call)
        except openai.OpenAIError as exc:
            # Includes connection drops and read timeouts mid-stream: the SDK wraps those as
            # APIConnectionError / APITimeoutError while iterating.
            raise _to_llm_error(exc) from exc

        content = "".join(text)
        tool_calls = tuple(calls[index].to_tool_call() for index in sorted(calls))
        yield ChatResult(
            content=content,
            model=model,
            usage=usage or estimate_usage(messages, tools or (), content, tool_calls),
            latency_ms=(perf_counter() - start) * 1000,
            tool_calls=tool_calls,
        )


@dataclass
class _PartialToolCall:
    """A tool call while it streams in. In the OpenAI format its first delta has the id and the
    name, and the arguments may be split over that and the following deltas, all with the same
    index. Ollama happens to send the whole call in one delta; other servers do not."""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def add(self, delta: ChoiceDeltaToolCall) -> None:
        if delta.id:
            self.id = delta.id
        if delta.function is not None:
            if delta.function.name:
                self.name = delta.function.name
            if delta.function.arguments:
                self.arguments += delta.function.arguments

    def to_tool_call(self) -> ToolCall:
        return ToolCall(id=self.id, name=self.name, arguments=self.arguments)


def _to_llm_error(exc: openai.OpenAIError) -> LLMError:
    """Wrap an SDK error, as TransientLLMError when the same request may succeed later: no
    connection or a timeout (APITimeoutError is an APIConnectionError), rate limited (429), or a
    server error (5xx). Any other status means the request itself was rejected, and an error event
    in the middle of a stream has no status at all; neither is retried."""
    transient = isinstance(exc, openai.APIConnectionError) or (
        isinstance(exc, openai.APIStatusError)
        and (exc.status_code == 429 or exc.status_code >= 500)
    )
    error_type = TransientLLMError if transient else LLMError
    return error_type(f"Ollama call failed: {exc}")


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
