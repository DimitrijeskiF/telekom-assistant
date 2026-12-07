"""The interface business logic depends on. Concrete providers live next to it (ollama.py) and
are chosen in ai_service.config.get_provider."""

from collections.abc import Sequence
from typing import Protocol

from ai_service.llm.types import ChatResult, Message


class LLMError(RuntimeError):
    """A model call failed (server unreachable, unknown model, bad request, ...). Providers wrap
    their SDK's exceptions in this, so callers never have to import the SDK to handle errors."""


class LLMProvider(Protocol):
    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResult:
        """Send the whole conversation and return the model's reply. `max_tokens=None` leaves
        the limit to the server. Raises LLMError when the call fails."""
        ...
