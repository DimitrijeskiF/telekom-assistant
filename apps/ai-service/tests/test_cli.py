"""ChatSession and the REPL against a fake LLMProvider. The fake does not inherit from anything:
it satisfies the Protocol by having matching chat(), stream() and chat_structured() methods."""

from collections.abc import Callable, Iterator, Sequence
from decimal import Decimal
from itertools import count
from typing import Any, Self

import pytest
from ai_service import cli
from ai_service.cli import ChatSession, TurnPrinter, format_stats, repl
from ai_service.config import DatabaseSettings
from ai_service.llm.budget import (
    REQUEST_OVERHEAD_TOKENS,
    ContextOverflowError,
    estimate_message_tokens,
    estimate_tools_tokens,
)
from ai_service.llm.pricing import ModelPrice
from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolCall, ToolSpec, Usage
from ai_service.prompts import Prompt
from ai_service.router.router import Router
from ai_service.router.schema import RouteDecision, RouteEntities
from ai_service.tools.loop import LIMIT_ANSWER, Tool, ToolRun
from pydantic import BaseModel, ConfigDict

SYSTEM = Message(role="system", content="SYS")
MAX_OUTPUT = 100
TEMPERATURE = 0.7  # neither the chat's 0.2 nor prompt-check's 0, so a pass-through shows
HUGE = "x" * 10_000
ROUTE = RouteDecision(intent="greeting", language="en", confidence=0.9)
CALL = ToolCall(id="call_1", name="echo", arguments='{"text": "hi"}')


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


ECHO = Tool(
    name="echo",
    description="Echo the text.",
    args_model=EchoArgs,
    handler=lambda args: f'{{"echo": "{args.text}"}}',
)


def user(text: str) -> Message:
    return Message(role="user", content=text)


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


def request_size(*messages: Message) -> int:
    """Estimated tokens of a request made of `messages`, as fit_history counts it."""
    return REQUEST_OVERHEAD_TOKENS + sum(estimate_message_tokens(m) for m in messages)


class FakeProvider:
    """chat() records the messages, temperature, max_tokens and tools of every call and answers
    from a script: a str is a text answer, a tuple of ToolCalls a reply that asks for them, and an
    LLMError is raised instead of answered. stream() streams chat()'s reply: its text in two
    chunks, then the result. chat_structured() records the routed text and returns ROUTE, or raises
    `route_error`."""

    def __init__(
        self, *replies: str | tuple[ToolCall, ...] | LLMError, route_error: LLMError | None = None
    ) -> None:
        self._replies = list(replies)
        self._route_error = route_error
        self.calls: list[list[Message]] = []
        self.temperatures: list[float] = []
        self.max_tokens: list[int | None] = []
        self.tools: list[list[ToolSpec] | None] = []
        self.routed: list[str] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        self.calls.append(list(messages))
        self.temperatures.append(temperature)
        self.max_tokens.append(max_tokens)
        self.tools.append(None if tools is None else list(tools))
        reply = self._replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return ChatResult(
            content=reply if isinstance(reply, str) else "",
            model="fake-model",
            usage=Usage(input_tokens=7, output_tokens=3),
            latency_ms=42.0,
            tool_calls=() if isinstance(reply, str) else reply,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        result = self.chat(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)
        half = len(result.content) // 2
        yield from (part for part in (result.content[:half], result.content[half:]) if part)
        yield result

    def chat_structured[ModelT: BaseModel](
        self,
        messages: Sequence[Message],
        response_model: type[ModelT],
        *,
        max_tokens: int | None = None,
    ) -> ModelT:
        self.routed.append(messages[-1].content)
        if self._route_error is not None:
            raise self._route_error
        return response_model.model_validate(ROUTE.model_dump())


def make_session(
    provider: FakeProvider, max_input_tokens: int = 4000, tools: Sequence[Tool[Any]] = ()
) -> ChatSession:
    return ChatSession(
        provider,
        "SYS",
        context_window=max_input_tokens + MAX_OUTPUT,
        max_output_tokens=MAX_OUTPUT,
        temperature=TEMPERATURE,
        tools=tools,
    )


# Input budget that fits the system prompt and one short turn, but not two.
ONE_TURN_BUDGET = request_size(SYSTEM, user("Q1"), assistant("A1"))


# --- ChatSession ---


def test_each_turn_sends_the_full_history_when_it_fits() -> None:
    provider = FakeProvider("A1", "A2")
    session = make_session(provider)

    session.send("Q1")
    turn = session.send("Q2")

    assert provider.calls == [
        [SYSTEM, user("Q1")],
        [SYSTEM, user("Q1"), assistant("A1"), user("Q2")],
    ]
    assert turn.dropped_turns == 0
    assert session.history == (SYSTEM, user("Q1"), assistant("A1"), user("Q2"), assistant("A2"))


def test_sends_its_temperature_and_max_output_tokens_as_max_tokens() -> None:
    provider = FakeProvider("A")

    make_session(provider).send("Q")

    assert provider.temperatures == [TEMPERATURE]
    assert provider.max_tokens == [MAX_OUTPUT]
    assert provider.tools == [None]  # no tools: a plain chat request, as before tools existed


def test_tool_definitions_come_out_of_the_input_budget() -> None:
    session = make_session(FakeProvider(), max_input_tokens=4000, tools=[ECHO])

    assert session.max_input_tokens == 4000 - estimate_tools_tokens([ECHO.spec])


def test_tool_turn_keeps_calls_and_results_in_history_and_sums_usage() -> None:
    provider = FakeProvider((CALL,), "Done.")
    session = make_session(provider, tools=[ECHO])

    turn = session.send("Q")

    assert turn.answer == "Done."
    assert provider.tools == [[ECHO.spec], [ECHO.spec]]
    assert session.history == (
        SYSTEM,
        user("Q"),
        Message(role="assistant", content="", tool_calls=(CALL,)),
        Message(role="tool", content='{"echo": "hi"}', tool_call_id=CALL.id),
        assistant("Done."),
    )
    assert session.usage == Usage(input_tokens=14, output_tokens=6)  # both model calls


def test_trims_oldest_turns_but_keeps_the_full_transcript() -> None:
    provider = FakeProvider("A1", "A2")
    session = make_session(provider, ONE_TURN_BUDGET)

    first = session.send("Q1")
    second = session.send("Q2")

    assert first.dropped_turns == 0
    assert second.dropped_turns == 1
    assert provider.calls[-1] == [SYSTEM, user("Q2")]
    assert session.history == (SYSTEM, user("Q1"), assistant("A1"), user("Q2"), assistant("A2"))


def test_message_too_long_raises_without_calling_the_model() -> None:
    provider = FakeProvider("A")
    session = make_session(provider, ONE_TURN_BUDGET)

    with pytest.raises(ContextOverflowError):
        session.send(HUGE)

    assert provider.calls == []
    assert session.history == (SYSTEM,)


def test_system_prompt_too_long_fails_when_the_session_starts() -> None:
    with pytest.raises(ContextOverflowError):
        ChatSession(
            FakeProvider(),
            HUGE,
            context_window=200,
            max_output_tokens=MAX_OUTPUT,
            temperature=TEMPERATURE,
        )


def test_failed_turn_leaves_history_and_usage_unchanged() -> None:
    provider = FakeProvider(LLMError("Ollama is down"), "A")
    session = make_session(provider)

    with pytest.raises(LLMError):
        session.send("lost")
    assert session.history == (SYSTEM,)
    assert session.usage == Usage(input_tokens=0, output_tokens=0)

    session.send("Q")
    assert provider.calls[-1] == [SYSTEM, user("Q")]


def test_usage_adds_up_over_calls() -> None:
    session = make_session(FakeProvider("A1", "A2"))

    session.send("Q1")
    session.send("Q2")

    assert session.usage == Usage(input_tokens=14, output_tokens=6)


# --- repl ---


def run_repl(
    monkeypatch: pytest.MonkeyPatch,
    session: ChatSession,
    inputs: list[str],
    price: ModelPrice | None = None,
    router_provider: FakeProvider | None = None,
    clock: Callable[[], float] | None = None,
) -> None:
    """Runs the REPL on `inputs`. The default clock moves one second each time it is read."""
    lines = iter(inputs)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))
    router = Router(
        router_provider or FakeProvider(),
        Prompt(name="router", version="v1", text="ROUTE"),
        context_window=8192,
    )
    repl(session, router, "hosted-model", price, clock=clock or count().__next__)


def test_repl_prints_the_route_decision_before_the_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    router_provider = FakeProvider()

    run_repl(
        monkeypatch, make_session(FakeProvider("Hello!")), ["hi", "/exit"], None, router_provider
    )

    out = capsys.readouterr().out
    assert router_provider.routed == ["hi"]
    assert out.index("[route greeting | en | conf 0.90]") < out.index("assistant> Hello!")


def test_repl_does_not_answer_when_routing_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider("A")
    router_provider = FakeProvider(route_error=LLMError("Ollama is down"))

    run_repl(monkeypatch, make_session(provider), ["hi", "/exit"], None, router_provider)

    assert "error: Ollama is down" in capsys.readouterr().err
    assert provider.calls == []


def test_route_line_shows_only_the_entities_the_message_stated() -> None:
    decision = RouteDecision(
        intent="billing",
        language="mk",
        confidence=0.921,
        entities=RouteEntities(plan_name="Max", period="2026-11"),
    )

    assert (
        cli.format_route(decision)
        == "[route billing | mk | conf 0.92 | plan_name=Max, period=2026-11]"
    )


def test_repl_prints_answer_stats_and_conversation_cost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider("Hello!")
    price = ModelPrice(input_usd_per_mtok=Decimal(1), output_usd_per_mtok=Decimal(2))
    # The clock is read when the answer starts, at its first chunk, and when the turn is done.
    clock = iter([10.0, 10.25, 11.5]).__next__

    run_repl(monkeypatch, make_session(provider), ["hi", "   ", "/exit"], price, clock=clock)

    out = capsys.readouterr().out
    assert "assistant> Hello!\n" in out  # streamed as "Hel" + "lo!", then the line ends
    assert "[fake-model | in 7 tok | out 3 tok | ttft 250 ms | total 1500 ms]" in out
    # (7 * $1 + 3 * $2) per million tokens
    assert "[conversation | in 7 tok | out 3 tok | ~$0.000013 on hosted-model]" in out
    assert len(provider.calls) == 1  # the blank line was skipped


def test_repl_says_when_the_cost_model_has_no_price(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_repl(monkeypatch, make_session(FakeProvider("A")), ["hi", "/exit"])

    out = capsys.readouterr().out
    assert "[conversation | in 7 tok | out 3 tok | hosted-model: no price in pricing.toml]" in out


def test_repl_warns_when_turns_are_dropped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = make_session(FakeProvider("A1", "A2"), ONE_TURN_BUDGET)

    run_repl(monkeypatch, session, ["Q1", "Q2", "/exit"])

    err = capsys.readouterr().err
    expected = f"warning: 1 oldest turn(s) left out to fit the {ONE_TURN_BUDGET}-token input budget"
    assert err.count("warning:") == 1  # only the second turn dropped anything
    assert expected in err


def test_repl_reports_errors_and_keeps_going(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = make_session(FakeProvider(LLMError("Ollama is down"), "Back up."), ONE_TURN_BUDGET)

    run_repl(monkeypatch, session, ["hi", HUGE, "hi again", "/exit"])

    captured = capsys.readouterr()
    assert "error: Ollama is down" in captured.err
    assert "error: the system prompt and the latest message need" in captured.err
    assert "assistant> Back up." in captured.out


def test_repl_prints_each_tool_call_before_the_answer_and_counts_both_calls(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = make_session(FakeProvider((CALL,), "Done."), tools=[ECHO])

    run_repl(monkeypatch, session, ["hi", "/exit"])

    out = capsys.readouterr().out
    tool_line = '[tool echo {"text": "hi"} -> {"echo": "hi"}]'
    assert out.index(tool_line) < out.index("assistant> Done.")
    assert "[fake-model | 2 calls | in 14 tok | out 6 tok | ttft 1000 ms | total 2000 ms]" in out


def test_repl_warns_when_the_tool_loop_gives_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = make_session(FakeProvider((CALL,), (CALL,), (CALL,)), tools=[ECHO])

    run_repl(monkeypatch, session, ["hi", "/exit"])

    captured = capsys.readouterr()
    assert "warning: no answer after 3 model calls" in captured.err
    assert f"assistant> {LIMIT_ANSWER}" in captured.out
    assert "ttft - | total 1000 ms" in captured.out  # no text streamed: the fallback is ours


class BreaksMidStream(FakeProvider):
    """Streams the start of an answer, then loses the connection."""

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        yield "Your bill is"
        raise LLMError("Ollama call failed: Connection error.")


def test_repl_ends_a_broken_answer_line_before_the_error_and_keeps_no_history(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = make_session(BreaksMidStream())

    run_repl(monkeypatch, session, ["my bill?", "/exit"])

    captured = capsys.readouterr()
    assert "assistant> Your bill is\n" in captured.out
    assert "error: Ollama call failed: Connection error." in captured.err
    assert session.history == (SYSTEM,)


# --- TurnPrinter and format_stats ---


def test_turn_printer_streams_text_and_puts_tool_lines_on_their_own_lines(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = TurnPrinter(iter([0.0, 0.5]).__next__)  # created at 0.0, first text at 0.5

    printer.text("Let me ")
    printer.text("check.")
    printer.tool_run(ToolRun(CALL, '{"echo": "hi"}'))
    printer.text("Done.")
    printer.end_line()

    lines = [
        "assistant> Let me check.",
        '[tool echo {"text": "hi"} -> {"echo": "hi"}]',
        "assistant> Done.",
    ]
    assert capsys.readouterr().out == "".join(f"{line}\n" for line in lines)
    assert printer.ttft_ms == 500.0


def test_stats_mark_estimated_tokens_and_a_turn_without_text() -> None:
    estimated = ChatResult(
        content="",
        model="fake-model",
        usage=Usage(input_tokens=7, output_tokens=3, estimated=True),
        latency_ms=42.0,
    )

    assert format_stats([estimated], None, 1234.4) == (
        "[fake-model | in ~7 tok | out ~3 tok | ttft - | total 1234 ms]"
    )


# --- main ---


class FakeConnection:
    """Stands in for the psycopg connection main() opens; records that it was closed."""

    def __init__(self) -> None:
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True


def set_prompt_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMPT_VERSION", "v1")
    monkeypatch.setenv("ROUTER_PROMPT_VERSION", "v1")


def test_main_with_a_customer_id_offers_get_bill_and_closes_the_connection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    set_prompt_versions(monkeypatch)
    for name, value in {"USER": "u", "PASSWORD": "p", "DB": "d"}.items():
        monkeypatch.setenv(f"POSTGRES_{name}", value)
    connection = FakeConnection()
    connected_with: list[DatabaseSettings] = []

    def fake_connect_db(settings: DatabaseSettings) -> FakeConnection:
        connected_with.append(settings)
        return connection

    monkeypatch.setattr(cli, "connect_db", fake_connect_db)
    provider = FakeProvider("A")
    monkeypatch.setattr(cli, "get_provider", lambda _settings: provider)
    lines = iter(["hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))

    assert cli.main(["--customer-id", "42"]) == 0

    assert "session: customer 42 | tools: get_bill" in capsys.readouterr().out
    assert [spec.name for spec in provider.tools[0] or []] == ["get_bill"]
    assert connected_with[0].db == "d"
    assert connection.closed


def test_main_with_a_customer_id_needs_the_postgres_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    set_prompt_versions(monkeypatch)
    for name in ("USER", "PASSWORD", "DB"):
        monkeypatch.delenv(f"POSTGRES_{name}", raising=False)

    assert cli.main(["--customer-id", "42"]) == 1
    assert "error: invalid POSTGRES_* configuration" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_main_rejects_a_customer_id_that_is_not_a_positive_number(value: str) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--customer-id", value])

    assert exc_info.value.code == 2  # argparse usage error


def test_main_routes_then_chats_with_the_configured_prompt_versions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    set_prompt_versions(monkeypatch)
    provider = FakeProvider("A")
    monkeypatch.setattr(cli, "get_provider", lambda _settings: provider)
    lines = iter(["hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))

    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "prompt: support v1 | router v1" in out
    assert "session: anonymous | tools: none" in out
    assert "[route greeting | en | conf 0.90]" in out
    assert provider.routed == ["hi"]
    assert provider.tools == [None]  # anonymous: no tools
    # Only make prompt-check uses temperature 0; the chat stays as customers would get it.
    assert provider.temperatures == [0.2]


def test_main_fails_on_an_unknown_prompt_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PROMPT_VERSION", "v999")

    assert cli.main([]) == 1
    err = capsys.readouterr().err
    assert "no prompt support v999" in err
    assert "(see PROMPT_VERSION in .env.example)" in err


def test_main_fails_on_an_unknown_router_prompt_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PROMPT_VERSION", "v1")
    monkeypatch.setenv("ROUTER_PROMPT_VERSION", "v999")

    assert cli.main([]) == 1
    err = capsys.readouterr().err
    assert "no prompt router v999" in err
    assert "(see ROUTER_PROMPT_VERSION in .env.example)" in err
