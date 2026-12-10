"""The interface business logic depends on. Concrete providers live next to it (ollama.py) and
are chosen in ai_service.config.get_provider."""

from collections.abc import Iterator, Sequence
from typing import Protocol

from pydantic import BaseModel

from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolSpec


class LLMError(RuntimeError):
    """A model call failed (server unreachable, unknown model, bad request, ...). Providers wrap
    their SDK's exceptions in this, so callers never have to import the SDK to handle errors."""


class TransientLLMError(LLMError):
    """A failure that the same request may not hit again: the server unreachable, a timeout, rate
    limited (429) or a server error (5xx). Providers raise this instead of LLMError for those, and
    ai_service.llm.retry retries only this. A request the server rejected (other 4xx) would fail
    the same way again, so it stays a plain LLMError."""


class StructuredOutputError(LLMError):
    """The model's reply did not validate against the requested model, even after one retry.
    `raw_outputs` holds the reply of every attempt, for logging."""

    def __init__(self, message: str, raw_outputs: Sequence[str]) -> None:
        super().__init__(message)
        self.raw_outputs = list(raw_outputs)


class LLMProvider(Protocol):
    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        """Send the whole conversation and return the model's reply. `max_tokens=None` leaves
        the limit to the server. With `tools`, the model may answer with ChatResult.tool_calls
        instead of text; running them is the caller's job. Transient failures are retried; raises
        LLMError when the call still fails."""
        ...

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        """Like chat(), but yield the reply's text in chunks (never empty ones) as the server
        produces it, then one ChatResult for the whole reply: content is all chunks joined,
        tool_calls are complete, and usage comes from the server or is estimated
        (usage.estimated). The request is sent when iteration starts.

        Transient failures are retried only until the first item has been yielded. After that a
        failure raises LLMError, so a caller never gets text from two attempts."""
        ...

    def chat_structured[ModelT: BaseModel](
        self,
        messages: Sequence[Message],
        response_model: type[ModelT],
        *,
        max_tokens: int | None = None,
    ) -> ModelT:
        """Return the reply as a validated `response_model` instance.

        Runs at temperature 0. Where the provider supports it, generation is constrained to the
        model's JSON schema; the reply is validated either way, and retried once with the
        validation error in the conversation. Raises StructuredOutputError if the retry fails too,
        and LLMError when a call fails."""
        ...
