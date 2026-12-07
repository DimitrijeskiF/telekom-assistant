"""ChatSession and the REPL against a fake LLMProvider. The fake does not inherit from anything:
it satisfies the Protocol by having a matching chat() method."""

from collections.abc import Sequence

import pytest
from ai_service.cli import ChatSession, repl
from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message, Usage

SYSTEM = Message(role="system", content="SYS")


def user(text: str) -> Message:
    return Message(role="user", content=text)


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


class FakeProvider:
    """Records the messages of every call and answers from a script; an LLMError in the script is
    raised instead of answered."""

    def __init__(self, *replies: str | LLMError) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResult:
        self.calls.append(list(messages))
        reply = self._replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return ChatResult(
            content=reply,
            model="fake-model",
            usage=Usage(input_tokens=7, output_tokens=3),
            latency_ms=42.0,
        )


def test_each_turn_sends_the_full_history() -> None:
    provider = FakeProvider("A1", "A2")
    session = ChatSession(provider, "SYS")

    session.send("Q1")
    session.send("Q2")

    assert provider.calls == [
        [SYSTEM, user("Q1")],
        [SYSTEM, user("Q1"), assistant("A1"), user("Q2")],
    ]
    assert session.history == (SYSTEM, user("Q1"), assistant("A1"), user("Q2"), assistant("A2"))


def test_failed_turn_leaves_history_unchanged() -> None:
    provider = FakeProvider(LLMError("Ollama is down"), "A")
    session = ChatSession(provider, "SYS")

    with pytest.raises(LLMError):
        session.send("lost")
    assert session.history == (SYSTEM,)

    session.send("Q")
    assert provider.calls[-1] == [SYSTEM, user("Q")]


def test_repl_prints_answer_and_stats_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = iter(["hi", "   ", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))
    provider = FakeProvider("Hello!")

    repl(provider)

    out = capsys.readouterr().out
    assert "assistant> Hello!" in out
    assert "[fake-model | in 7 tok | out 3 tok | 42 ms]" in out
    assert len(provider.calls) == 1  # the blank line was skipped


def test_repl_reports_errors_and_keeps_going(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = iter(["hi", "hi again", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))

    repl(FakeProvider(LLMError("Ollama is down"), "Back up."))

    captured = capsys.readouterr()
    assert "error: Ollama is down" in captured.err
    assert "assistant> Back up." in captured.out
