"""`python -m ai_service.cli` (make chat): a minimal chat REPL for trying the configured model."""

import sys
import tomllib
from typing import NamedTuple

from pydantic import ValidationError

from ai_service.config import Settings, get_provider
from ai_service.llm.budget import ContextOverflowError, fit_history
from ai_service.llm.pricing import ModelPrice, load_prices
from ai_service.llm.provider import LLMError, LLMProvider
from ai_service.llm.types import ChatResult, Message, Usage
from ai_service.prompts import PromptError, load_prompt
from ai_service.router.router import Router
from ai_service.router.schema import RouteDecision

# A little sampling variety, as a customer would get it. make prompt-check uses 0 instead, see
# ai_service.prompt_check.TEMPERATURE.
CHAT_TEMPERATURE = 0.2


class Turn(NamedTuple):
    result: ChatResult
    dropped_turns: int  # oldest turns left out of this request to fit the input budget


class ChatSession:
    """One conversation, kept in memory. The model is stateless, so every turn sends the history
    again: as much of it as fits the context window after reserving room for the answer."""

    def __init__(
        self,
        provider: LLMProvider,
        system_prompt: str,
        *,
        context_window: int,
        max_output_tokens: int,
        temperature: float,
    ) -> None:
        self._provider = provider
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._max_input_tokens = context_window - max_output_tokens
        self._history: list[Message] = [Message(role="system", content=system_prompt)]
        self._usage = Usage(input_tokens=0, output_tokens=0)
        # Fail now, not on every message, if the system prompt alone cannot fit.
        fit_history(self._history, self._max_input_tokens)

    @property
    def history(self) -> tuple[Message, ...]:
        """The full transcript, including turns no longer sent to the model."""
        return tuple(self._history)

    @property
    def max_input_tokens(self) -> int:
        return self._max_input_tokens

    @property
    def usage(self) -> Usage:
        """Tokens of all calls so far. Every call resends the history, so this grows faster than
        the transcript; it is what a hosted API would bill."""
        return self._usage

    def send(self, text: str) -> Turn:
        user = Message(role="user", content=text)
        # Raises ContextOverflowError before any call if the message cannot fit.
        messages, dropped_turns = fit_history([*self._history, user], self._max_input_tokens)
        result = self._provider.chat(
            messages, temperature=self._temperature, max_tokens=self._max_output_tokens
        )
        # Change state only after a successful call: if it raises, the history stays as it was,
        # instead of keeping a user message with no answer that the next turn would send again.
        self._history += [user, Message(role="assistant", content=result.content)]
        self._usage = Usage(
            input_tokens=self._usage.input_tokens + result.usage.input_tokens,
            output_tokens=self._usage.output_tokens + result.usage.output_tokens,
        )
        return Turn(result, dropped_turns)


def format_stats(result: ChatResult) -> str:
    return (
        f"[{result.model} | in {result.usage.input_tokens} tok"
        f" | out {result.usage.output_tokens} tok | {result.latency_ms:.0f} ms]"
    )


def format_conversation(usage: Usage, cost_model: str, price: ModelPrice | None) -> str:
    cost = (
        f"~${price.cost(usage):.6f} on {cost_model}"
        if price is not None
        else f"{cost_model}: no price in pricing.toml"
    )
    return f"[conversation | in {usage.input_tokens} tok | out {usage.output_tokens} tok | {cost}]"


def format_route(decision: RouteDecision) -> str:
    """Debug line for a route decision; entities only when the message stated them."""
    entities = ", ".join(
        f"{name}={value}" for name, value in decision.entities if value is not None
    )
    parts = [decision.intent, decision.language, f"conf {decision.confidence:.2f}"]
    return f"[route {' | '.join([*parts, entities] if entities else parts)}]"


def repl(session: ChatSession, router: Router, cost_model: str, price: ModelPrice | None) -> None:
    """Routes each message (shown as a debug line, not used for the answer yet), then answers it.
    `price` is the price of `cost_model`, or None when pricing.toml has none for it."""
    print("TelekomMK chat. Type /exit to quit.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl-D / Ctrl-C at the prompt
            print()
            return
        if not text:
            continue
        if text == "/exit":
            return
        try:
            print(format_route(router.route(text)))
            turn = session.send(text)
        except (LLMError, ContextOverflowError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            continue
        if turn.dropped_turns:
            print(
                f"warning: {turn.dropped_turns} oldest turn(s) left out to fit the"
                f" {session.max_input_tokens}-token input budget",
                file=sys.stderr,
            )
        print(f"assistant> {turn.result.content}")
        print(format_stats(turn.result))
        print(format_conversation(session.usage, cost_model, price))


def main() -> int:
    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"error: invalid configuration (see .env.example)\n{exc}", file=sys.stderr)
        return 1
    try:
        prices = load_prices()
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        print(f"error: invalid ai_service/llm/pricing.toml\n{exc}", file=sys.stderr)
        return 1
    try:
        prompt = load_prompt("support", settings.prompt_version)
    except PromptError as exc:
        print(f"error: {exc} (see PROMPT_VERSION in .env.example)", file=sys.stderr)
        return 1
    try:
        router_prompt = load_prompt("router", settings.router_prompt_version)
    except PromptError as exc:
        print(f"error: {exc} (see ROUTER_PROMPT_VERSION in .env.example)", file=sys.stderr)
        return 1
    provider = get_provider(settings)
    router = Router(provider, router_prompt, context_window=settings.llm_context_window)
    try:
        session = ChatSession(
            provider,
            prompt.text,
            context_window=settings.llm_context_window,
            max_output_tokens=settings.llm_max_output_tokens,
            temperature=CHAT_TEMPERATURE,
        )
    except ContextOverflowError as exc:
        print(f"error: {exc} (see LLM_CONTEXT_WINDOW in .env.example)", file=sys.stderr)
        return 1
    cost_model = settings.llm_cost_reference_model
    print(f"prompt: {prompt.name} {prompt.version} | {router_prompt.name} {router_prompt.version}")
    try:
        repl(session, router, cost_model, prices.get(cost_model))
    except KeyboardInterrupt:  # Ctrl-C while waiting for the model
        print()
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
