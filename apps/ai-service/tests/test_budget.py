"""Token estimate and history trimming. Budgets are built from estimate_message_tokens, so the tests
check the trimming rules, not the exact numbers of the heuristic."""

import pytest
from ai_service.llm.budget import (
    MESSAGE_OVERHEAD_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    ContextOverflowError,
    FitResult,
    estimate_message_tokens,
    estimate_tokens,
    estimate_tools_tokens,
    estimate_usage,
    fit_history,
)
from ai_service.llm.types import Message, ToolCall, ToolSpec, Usage

SYSTEM = Message(role="system", content="You are the TelekomMK support assistant.")
HUGE = "x" * 10_000
CALL = ToolCall(id="call_1", name="get_bill", arguments='{"period": "2026-11"}')


def user(text: str) -> Message:
    return Message(role="user", content=text)


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


def request_size(*messages: Message) -> int:
    """Estimated tokens of a request made of `messages`, as fit_history counts it."""
    return REQUEST_OVERHEAD_TOKENS + sum(estimate_message_tokens(m) for m in messages)


# --- estimate_tokens ---


def test_estimate_of_empty_text_is_zero() -> None:
    assert estimate_tokens("") == 0


def test_estimate_is_utf8_bytes_over_four_rounded_up() -> None:
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_estimate_charges_cyrillic_double() -> None:
    # Same 8 letters; Cyrillic letters are 2 bytes each in UTF-8.
    assert estimate_tokens("zdravoto") == 2
    assert estimate_tokens("здравото") == 4


def test_message_estimate_counts_tool_call_names_and_arguments() -> None:
    message = Message(role="assistant", content="", tool_calls=(CALL, CALL))

    expected = 2 * estimate_tokens(CALL.name + CALL.arguments) + MESSAGE_OVERHEAD_TOKENS
    assert estimate_message_tokens(message) == expected


def test_tools_estimate_is_zero_without_tools_and_grows_with_each_tool() -> None:
    spec = ToolSpec(name="get_bill", description="Get the bill.", parameters={"type": "object"})

    assert estimate_tools_tokens([]) == 0
    assert 0 < estimate_tools_tokens([spec]) < estimate_tools_tokens([spec, spec])


def test_usage_estimate_counts_the_request_as_budgeted_and_the_reply() -> None:
    spec = ToolSpec(name="get_bill", description="Get the bill.", parameters={"type": "object"})
    messages = [SYSTEM, user("What is my bill?")]

    usage = estimate_usage(messages, [spec], "Here it is.", [CALL])

    assert usage == Usage(
        input_tokens=request_size(*messages) + estimate_tools_tokens([spec]),
        output_tokens=estimate_tokens("Here it is.") + estimate_tokens(CALL.name + CALL.arguments),
        estimated=True,
    )


# --- fit_history ---


def test_empty_history_fits_any_budget() -> None:
    assert fit_history([], 0) == FitResult([], 0)


def test_system_prompt_alone_is_kept() -> None:
    assert fit_history([SYSTEM], request_size(SYSTEM)) == FitResult([SYSTEM], 0)


def test_history_that_fits_exactly_is_unchanged() -> None:
    history = [SYSTEM, user("Q1"), assistant("A1"), user("Q2")]

    assert fit_history(history, request_size(*history)) == FitResult(history, 0)


def test_drops_oldest_turns_first_and_keeps_the_system_prompt() -> None:
    history = [SYSTEM, user("Q1"), assistant("A1"), user("Q2"), assistant("A2"), user("Q3")]
    kept = [SYSTEM, user("Q2"), assistant("A2"), user("Q3")]

    assert fit_history(history, request_size(*kept)) == FitResult(kept, 1)


def test_never_splits_a_turn() -> None:
    # Turn 1 has four messages. One token too few drops all of them, so the request never starts
    # with an answer or a tool result whose question is gone.
    turn_1 = [
        user("Q1"),
        Message(role="assistant", content="", tool_calls=(CALL,)),
        Message(role="tool", content="tool result", tool_call_id=CALL.id),
        assistant("A1"),
    ]
    history = [SYSTEM, *turn_1, user("Q2")]

    assert fit_history(history, request_size(*history) - 1) == FitResult([SYSTEM, user("Q2")], 1)


def test_a_turn_that_does_not_fit_also_drops_every_older_turn() -> None:
    # Turns 1 and 3 would fit together, but keeping them would leave a gap where turn 2 was.
    history = [SYSTEM, user("Q1"), assistant("A1"), user(HUGE), assistant("A2"), user("Q3")]
    budget = request_size(SYSTEM, user("Q1"), assistant("A1"), user("Q3"))

    assert fit_history(history, budget) == FitResult([SYSTEM, user("Q3")], 2)


def test_one_huge_old_message_is_dropped_with_its_turn() -> None:
    history = [SYSTEM, user("Q1"), assistant(HUGE), user("Q2")]

    assert fit_history(history, request_size(SYSTEM, user("Q2"))) == FitResult(
        [SYSTEM, user("Q2")], 1
    )


@pytest.mark.parametrize(
    "history",
    [
        [user(HUGE)],
        [SYSTEM, user("Q1"), assistant("A1"), user(HUGE)],
    ],
    ids=["only-message", "after-history"],
)
def test_one_huge_newest_message_raises(history: list[Message]) -> None:
    pinned = [m for m in history if m.role == "system"]

    with pytest.raises(ContextOverflowError) as exc_info:
        fit_history(history, 100)

    assert exc_info.value.required_tokens == request_size(*pinned, user(HUGE))
    assert exc_info.value.max_input_tokens == 100


@pytest.mark.parametrize(
    "turns", [[], [user("Q1"), assistant("A1"), user("Q2")]], ids=["no-turns", "with-turns"]
)
def test_system_prompt_that_alone_exceeds_the_budget_raises(turns: list[Message]) -> None:
    system = Message(role="system", content=HUGE)

    with pytest.raises(ContextOverflowError):
        fit_history([system, *turns], request_size(system) - 1)
