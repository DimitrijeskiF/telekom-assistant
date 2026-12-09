"""complete_structured: validation and the single retry, against a scripted model function."""

from collections.abc import Sequence

import pytest
from ai_service.llm.provider import LLMError, StructuredOutputError
from ai_service.llm.structured import complete_structured
from ai_service.llm.types import Message
from pydantic import BaseModel, Field


class Label(BaseModel):
    name: str
    score: float = Field(ge=0, le=1)


MESSAGES = [Message(role="system", content="Classify."), Message(role="user", content="hi")]
VALID = '{"name": "a", "score": 0.5}'


class ScriptedModel:
    """Stands in for one model call: returns the scripted raw replies in order (an LLMError in the
    script is raised instead) and records the conversation each call received."""

    def __init__(self, *replies: str | LLMError) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    def __call__(self, conversation: Sequence[Message]) -> str:
        self.calls.append(list(conversation))
        reply = self._replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return reply


def test_valid_reply_needs_one_call() -> None:
    model = ScriptedModel(VALID)

    assert complete_structured(model, MESSAGES, Label) == Label(name="a", score=0.5)
    assert model.calls == [MESSAGES]


def test_invalid_json_is_retried_with_the_reply_and_the_error() -> None:
    broken = '{"name": "a", "sco'
    model = ScriptedModel(broken, VALID)
    messages = list(MESSAGES)

    assert complete_structured(model, messages, Label) == Label(name="a", score=0.5)

    retry = model.calls[1]
    assert retry[:2] == MESSAGES
    assert retry[2] == Message(role="assistant", content=broken)
    assert retry[3].role == "user"
    assert "reply: Invalid JSON" in retry[3].content
    assert messages == MESSAGES  # the caller's list is not extended


def test_schema_violation_is_retried_with_the_field_and_the_rule(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Valid JSON that a grammar lets through: it constrains the shape, not a number's maximum.
    model = ScriptedModel('{"name": "a", "score": 4}', VALID)

    assert complete_structured(model, MESSAGES, Label) == Label(name="a", score=0.5)

    assert "score: Input should be less than or equal to 1" in model.calls[1][3].content
    assert "invalid Label reply, retrying" in caplog.text


def test_two_invalid_replies_raise_with_both_raw_outputs() -> None:
    model = ScriptedModel("not json", '{"name": "a"}')

    with pytest.raises(StructuredOutputError, match="score: Field required") as excinfo:
        complete_structured(model, MESSAGES, Label)

    assert excinfo.value.raw_outputs == ["not json", '{"name": "a"}']
    assert len(model.calls) == 2  # one retry, no more


def test_a_failed_call_is_not_retried() -> None:
    model = ScriptedModel(LLMError("Ollama is down"), VALID)

    with pytest.raises(LLMError, match="Ollama is down"):
        complete_structured(model, MESSAGES, Label)

    assert len(model.calls) == 1
