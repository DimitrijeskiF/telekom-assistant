"""`python -m ai_service.cli` (make chat): a minimal chat REPL for trying the configured model.

`--customer-id 42` (make chat CUSTOMER_ID=42) simulates that customer being logged in: the session,
not the model, then fixes whose data the billing tools read."""

import argparse
import sys
import tomllib
from collections.abc import Sequence
from functools import partial
from typing import Any

import psycopg
from pydantic import ValidationError

from ai_service.config import DatabaseSettings, Settings, connect_db, get_provider
from ai_service.llm.budget import ContextOverflowError, estimate_tools_tokens, fit_history
from ai_service.llm.pricing import ModelPrice, load_prices
from ai_service.llm.provider import LLMError, LLMProvider
from ai_service.llm.types import ChatResult, Message, Usage
from ai_service.prompts import Prompt, PromptError, load_prompt
from ai_service.router.router import Router
from ai_service.router.schema import RouteDecision
from ai_service.tools.billing import fetch_bill, get_bill_tool
from ai_service.tools.loop import MAX_ROUNDS, Tool, ToolLoopResult, ToolRun, run_tool_loop

# A little sampling variety, as a customer would get it. make prompt-check uses 0 instead, see
# ai_service.prompt_check.TEMPERATURE.
CHAT_TEMPERATURE = 0.2


class ChatSession:
    """One conversation, kept in memory. The model is stateless, so every turn sends the history
    again: as much of it as fits the context window after reserving room for the answer and for
    the tool definitions."""

    def __init__(
        self,
        provider: LLMProvider,
        system_prompt: str,
        *,
        context_window: int,
        max_output_tokens: int,
        temperature: float,
        tools: Sequence[Tool[Any]] = (),
    ) -> None:
        self._provider = provider
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._tools = tuple(tools)
        # Every request carries the tool definitions, so they come out of the input budget.
        tools_tokens = estimate_tools_tokens([tool.spec for tool in self._tools])
        self._max_input_tokens = context_window - max_output_tokens - tools_tokens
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

    def send(self, text: str) -> ToolLoopResult:
        """Answer `text`, running the tools the model asks for (at most MAX_ROUNDS model calls).
        Raises ContextOverflowError before any call if the message cannot fit, and LLMError if a
        model call fails."""
        user = Message(role="user", content=text)
        turn = run_tool_loop(
            self._provider,
            [*self._history, user],
            self._tools,
            max_input_tokens=self._max_input_tokens,
            temperature=self._temperature,
            max_tokens=self._max_output_tokens,
        )
        # Change state only after the whole turn succeeded: if a call raises, the history stays as
        # it was, instead of keeping a user message with no answer that the next turn would send
        # again. The tool calls and results stay in the history, so later turns can refer to them.
        self._history += [user, *turn.messages]
        self._usage = Usage(
            input_tokens=self._usage.input_tokens + sum(r.usage.input_tokens for r in turn.results),
            output_tokens=self._usage.output_tokens
            + sum(r.usage.output_tokens for r in turn.results),
        )
        return turn


def format_stats(results: Sequence[ChatResult]) -> str:
    """Tokens and latency of one turn, summed over its model calls."""
    calls = f" | {len(results)} calls" if len(results) > 1 else ""
    input_tokens = sum(r.usage.input_tokens for r in results)
    output_tokens = sum(r.usage.output_tokens for r in results)
    latency_ms = sum(r.latency_ms for r in results)
    return (
        f"[{results[-1].model}{calls} | in {input_tokens} tok"
        f" | out {output_tokens} tok | {latency_ms:.0f} ms]"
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


def format_tool_run(run: ToolRun) -> str:
    """Debug line for one tool call: the arguments raw, as the model wrote them, so an invalid call
    shows what was wrong with it, and the result exactly as the model got it back."""
    return f"[tool {run.call.name} {run.call.arguments} -> {run.output}]"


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
        for run in turn.tool_runs:
            print(format_tool_run(run))
        if turn.hit_limit:
            print(
                f"warning: no answer after {MAX_ROUNDS} model calls; sent the fallback answer",
                file=sys.stderr,
            )
        print(f"assistant> {turn.answer}")
        print(format_stats(turn.results))
        print(format_conversation(session.usage, cost_model, price))


def _customer_id(value: str) -> int:
    try:
        customer_id = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if customer_id < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more: {customer_id}")
    return customer_id


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_service.cli",
        description="Chat with the configured model. Without --customer-id the chat is anonymous "
        "and the model has no tools.",
    )
    parser.add_argument(
        "--customer-id",
        type=_customer_id,
        help="simulate this logged-in customer and give the model the billing tools for them "
        "(needs make up and make seed)",
    )
    args = parser.parse_args(argv)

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

    if args.customer_id is None:
        return _chat(settings, prices, prompt, router_prompt, "anonymous", [])
    try:
        conn = connect_db(DatabaseSettings())
    except ValidationError as exc:
        print(f"error: invalid POSTGRES_* configuration (see .env.example)\n{exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        hint = "check that `make up` is running and the POSTGRES_* values in .env"
        print(f"error: cannot connect to Postgres ({hint})\n{exc}", file=sys.stderr)
        return 1
    with conn:
        # The customer id comes from the session (here: the command line), and is bound into the
        # tool when it is built. Nothing the model sends can change it.
        tools = [get_bill_tool(args.customer_id, partial(fetch_bill, conn))]
        return _chat(settings, prices, prompt, router_prompt, f"customer {args.customer_id}", tools)


def _chat(
    settings: Settings,
    prices: dict[str, ModelPrice],
    prompt: Prompt,
    router_prompt: Prompt,
    login: str,
    tools: Sequence[Tool[Any]],
) -> int:
    provider = get_provider(settings)
    router = Router(provider, router_prompt, context_window=settings.llm_context_window)
    try:
        session = ChatSession(
            provider,
            prompt.text,
            context_window=settings.llm_context_window,
            max_output_tokens=settings.llm_max_output_tokens,
            temperature=CHAT_TEMPERATURE,
            tools=tools,
        )
    except ContextOverflowError as exc:
        print(f"error: {exc} (see LLM_CONTEXT_WINDOW in .env.example)", file=sys.stderr)
        return 1
    cost_model = settings.llm_cost_reference_model
    print(f"prompt: {prompt.name} {prompt.version} | {router_prompt.name} {router_prompt.version}")
    tool_names = ", ".join(tool.name for tool in tools) or "none"
    print(f"session: {login} | tools: {tool_names}")
    try:
        repl(session, router, cost_model, prices.get(cost_model))
    except KeyboardInterrupt:  # Ctrl-C while waiting for the model
        print()
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
