"""Classify one customer message into a RouteDecision, with the versioned router prompt."""

import logging

from ai_service.llm.budget import fit_history
from ai_service.llm.provider import LLMProvider, StructuredOutputError
from ai_service.llm.types import Message
from ai_service.prompts import Prompt
from ai_service.router.schema import RouteDecision

logger = logging.getLogger(__name__)

# A decision is 20-80 tokens of JSON. The cap bounds the cost of a runaway reply; a reply cut off
# by it is invalid JSON, so it ends in the retry and then in FALLBACK.
ROUTER_MAX_OUTPUT_TOKENS = 256

# What route() returns when the model's reply does not validate even after the retry. "mk" is the
# default language the router prompt also uses; confidence 0 so that nothing downstream can take
# it for a real classification.
FALLBACK = RouteDecision(intent="unknown", language="mk", confidence=0.0)


class Router:
    def __init__(self, provider: LLMProvider, prompt: Prompt, *, context_window: int) -> None:
        self._provider = provider
        self._prompt = prompt
        self._max_input_tokens = context_window - ROUTER_MAX_OUTPUT_TOKENS

    @property
    def prompt(self) -> Prompt:
        return self._prompt

    def route(self, text: str) -> RouteDecision:
        """Classify `text`, the customer's latest message, on its own: no conversation history.

        Raises ContextOverflowError before any call if the prompt and `text` do not fit (instead of
        letting the server cut the prompt silently), and LLMError if a model call fails. A reply
        that stays invalid is not an error: it is logged and gives FALLBACK."""
        messages = [
            Message(role="system", content=self._prompt.text),
            Message(role="user", content=text),
        ]
        fit_history(messages, self._max_input_tokens)
        try:
            return self._provider.chat_structured(
                messages, RouteDecision, max_tokens=ROUTER_MAX_OUTPUT_TOKENS
            )
        except StructuredOutputError as exc:
            logger.warning("router fell back to unknown: %s; raw outputs: %r", exc, exc.raw_outputs)
            return FALLBACK
