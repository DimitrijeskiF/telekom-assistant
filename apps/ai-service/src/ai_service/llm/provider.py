"""The interface business logic depends on. Concrete providers live next to it (ollama.py) and
are chosen in ai_service.config.get_provider."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel

from ai_service.llm.types import ChatResult, Message, ToolSpec


class LLMError(RuntimeError):
    """A model call failed (server unreachable, unknown model, bad request, ...). Providers wrap
    their SDK's exceptions in this, so callers never have to import the SDK to handle errors."""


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
        instead of text; running them is the caller's job. Raises LLMError when the call fails."""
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
