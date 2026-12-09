"""The router against a fake LLMProvider, the RouteDecision schema, and the shipped router prompt.

The fake replays scripted raw model replies through the real complete_structured, so validation,
the retry and the fallback all run; only the model is fake."""

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from ai_service.llm.budget import ContextOverflowError, estimate_tokens
from ai_service.llm.provider import LLMError
from ai_service.llm.structured import complete_structured
from ai_service.llm.types import ChatResult, Message
from ai_service.prompts import Prompt, load_prompt
from ai_service.router.evaluate import load_labeled
from ai_service.router.router import FALLBACK, ROUTER_MAX_OUTPUT_TOKENS, Router
from ai_service.router.schema import INTENTS, RouteDecision, RouteEntities
from pydantic import BaseModel, ValidationError

PROMPT = Prompt(name="router", version="v1", text="ROUTE")
LABELED = Path(__file__).resolve().parents[3] / "evals/router/labeled.yaml"
# Agreed size limit for the router prompt: it is sent before every answer, on top of the support
# prompt's call, so it must stay short.
ROUTER_PROMPT_MAX_TOKENS = 400

VALID = (
    '{"intent": "billing", "language": "mk", "confidence": 0.9, "entities": {"period": "2026-11"}}'
)
BROKEN_JSON = '{"intent": "billing", "lang'
UNKNOWN_INTENT = '{"intent": "refund", "language": "mk", "confidence": 0.9}'


class FakeProvider:
    """An LLMProvider whose model answers with scripted raw strings. An LLMError in the script is
    raised instead, like a failed call."""

    def __init__(self, *replies: str | LLMError) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []
        self.max_tokens: list[int | None] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResult:
        raise AssertionError("the router only uses chat_structured")

    def chat_structured[ModelT: BaseModel](
        self,
        messages: Sequence[Message],
        response_model: type[ModelT],
        *,
        max_tokens: int | None = None,
    ) -> ModelT:
        self.max_tokens.append(max_tokens)

        def complete(conversation: Sequence[Message]) -> str:
            self.calls.append(list(conversation))
            reply = self._replies.pop(0)
            if isinstance(reply, LLMError):
                raise reply
            return reply

        return complete_structured(complete, messages, response_model)


def route(provider: FakeProvider, text: str, context_window: int = 4096) -> RouteDecision:
    return Router(provider, PROMPT, context_window=context_window).route(text)


# --- route: the three requested cases ---


def test_valid_json_becomes_a_route_decision() -> None:
    provider = FakeProvider(VALID)

    decision = route(provider, "Колку изнесува сметката за ноември 2026?")

    assert decision == RouteDecision(
        intent="billing",
        language="mk",
        confidence=0.9,
        entities=RouteEntities(period="2026-11"),
    )
    assert provider.calls == [
        [
            Message(role="system", content="ROUTE"),
            Message(role="user", content="Колку изнесува сметката за ноември 2026?"),
        ]
    ]
    assert provider.max_tokens == [ROUTER_MAX_OUTPUT_TOKENS]


def test_invalid_json_then_valid_json_on_the_retry() -> None:
    provider = FakeProvider(BROKEN_JSON, VALID)

    decision = route(provider, "сметка")

    assert decision.intent == "billing"
    assert len(provider.calls) == 2
    assert provider.calls[1][2] == Message(role="assistant", content=BROKEN_JSON)


def test_invalid_twice_falls_back_to_unknown_and_logs_the_raw_output(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = FakeProvider(BROKEN_JSON, UNKNOWN_INTENT)

    with caplog.at_level(logging.WARNING, logger="ai_service.router.router"):
        decision = route(provider, "?")

    assert decision == FALLBACK
    assert (decision.intent, decision.confidence) == ("unknown", 0.0)
    assert "router fell back to unknown" in caplog.text
    assert BROKEN_JSON in caplog.text
    assert '"intent": "refund"' in caplog.text
    assert len(provider.calls) == 2


# --- route: errors that are not the model's reply ---


def test_a_failed_call_raises_instead_of_falling_back() -> None:
    provider = FakeProvider(LLMError("Ollama is down"))

    with pytest.raises(LLMError, match="Ollama is down"):
        route(provider, "hi")


def test_message_too_long_raises_before_any_call() -> None:
    provider = FakeProvider()

    with pytest.raises(ContextOverflowError):
        route(provider, "x" * 10_000, context_window=ROUTER_MAX_OUTPUT_TOKENS + 200)

    assert provider.calls == []


# --- RouteDecision ---


def decision_data(**overrides: object) -> dict[str, object]:
    return {"intent": "billing", "language": "mk", "confidence": 0.5} | overrides


def test_entities_default_to_none() -> None:
    decision = RouteDecision.model_validate(decision_data())

    assert decision.entities == RouteEntities(plan_name=None, period=None, city=None)


@pytest.mark.parametrize(
    "data",
    [
        decision_data(confidence=1.01),
        decision_data(confidence=-0.1),
        decision_data(intent="refund"),
        decision_data(language="de"),
        decision_data(entities={"period": "2026-13"}),
        decision_data(entities={"period": "2026-1"}),
        decision_data(entities={"period": "11/2026"}),
        decision_data(reason="looks like billing"),
        decision_data(entities={"street": "Partizanska"}),
    ],
    ids=[
        "confidence-above-1",
        "confidence-below-0",
        "unknown-intent",
        "unknown-language",
        "month-13",
        "one-digit-month",
        "wrong-period-format",
        "extra-key",
        "extra-entity",
    ],
)
def test_rejects_invalid_decisions(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RouteDecision.model_validate(data)


def test_json_schema_lists_the_intents_and_forbids_extra_keys() -> None:
    # This schema becomes Ollama's grammar: extra keys must be impossible there too.
    schema = RouteDecision.model_json_schema()

    assert schema["properties"]["intent"]["enum"] == list(INTENTS)
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["RouteEntities"]["additionalProperties"] is False


# --- the shipped router prompt ---


def test_router_v1_defines_every_intent_and_fits_its_budget() -> None:
    text = load_prompt("router", "v1").text

    missing = [intent for intent in INTENTS if f"- {intent}:" not in text]
    assert missing == []  # an intent added to the schema must be explained to the model too
    assert estimate_tokens(text) <= ROUTER_PROMPT_MAX_TOKENS


def test_no_prompt_example_appears_in_the_labeled_eval() -> None:
    # The prompt quotes its examples. If one shows up in an eval message, the eval partly grades the
    # model on text it was shown. Short quotes ("mk", "en") are field values, not examples.
    text = load_prompt("router", "v1").text
    examples = [q.casefold() for q in re.findall(r'"([^"]+)"', text) if len(q) > 3]
    items = load_labeled(LABELED)

    leaks = [(i.id, e) for i in items for e in examples if e in i.text.casefold()]
    assert examples  # the regex still finds the examples
    assert leaks == []
