"""ChatSession and the REPL against a fake LLMProvider. The fake does not inherit from anything:
it satisfies the Protocol by having a matching chat() method."""

from collections.abc import Sequence
from decimal import Decimal

import pytest
from ai_service import cli
from ai_service.cli import ChatSession, repl
from ai_service.llm.budget import (
    REQUEST_OVERHEAD_TOKENS,
    ContextOverflowError,
    estimate_message_tokens,
)
from ai_service.llm.pricing import ModelPrice
from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message, Usage

SYSTEM = Message(role="system", content="SYS")
MAX_OUTPUT = 100
TEMPERATURE = 0.7  # neither the chat's 0.2 nor prompt-check's 0, so a pass-through shows
HUGE = "x" * 10_000


def user(text: str) -> Message:
    return Message(role="user", content=text)


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


def request_size(*messages: Message) -> int:
    """Estimated tokens of a request made of `messages`, as fit_history counts it."""
    return REQUEST_OVERHEAD_TOKENS + sum(estimate_message_tokens(m) for m in messages)


class FakeProvider:
    """Records the messages, temperature and max_tokens of every call and answers from a script; an
    LLMError in the script is raised instead of answered."""

    def __init__(self, *replies: str | LLMError) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []
        self.temperatures: list[float] = []
        self.max_tokens: list[int | None] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResult:
        self.calls.append(list(messages))
        self.temperatures.append(temperature)
        self.max_tokens.append(max_tokens)
        reply = self._replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return ChatResult(
            content=reply,
            model="fake-model",
            usage=Usage(input_tokens=7, output_tokens=3),
            latency_ms=42.0,
        )


def make_session(provider: FakeProvider, max_input_tokens: int = 4000) -> ChatSession:
    return ChatSession(
        provider,
        "SYS",
        context_window=max_input_tokens + MAX_OUTPUT,
        max_output_tokens=MAX_OUTPUT,
        temperature=TEMPERATURE,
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
) -> None:
    lines = iter(inputs)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))
    repl(session, "hosted-model", price)


def test_repl_prints_answer_stats_and_conversation_cost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider("Hello!")
    price = ModelPrice(input_usd_per_mtok=Decimal(1), output_usd_per_mtok=Decimal(2))

    run_repl(monkeypatch, make_session(provider), ["hi", "   ", "/exit"], price)

    out = capsys.readouterr().out
    assert "assistant> Hello!" in out
    assert "[fake-model | in 7 tok | out 3 tok | 42 ms]" in out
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


# --- main ---


def test_main_chats_with_the_support_prompt_of_prompt_version_at_temperature_0_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PROMPT_VERSION", "v1")
    provider = FakeProvider("A")
    monkeypatch.setattr(cli, "get_provider", lambda _settings: provider)
    lines = iter(["hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))

    assert cli.main() == 0
    assert "prompt: support v1" in capsys.readouterr().out
    # Only make prompt-check uses temperature 0; the chat stays as customers would get it.
    assert provider.temperatures == [0.2]


def test_main_fails_on_an_unknown_prompt_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PROMPT_VERSION", "v999")

    assert cli.main() == 1
    err = capsys.readouterr().err
    assert "no prompt support v999" in err
    assert "(see PROMPT_VERSION in .env.example)" in err
