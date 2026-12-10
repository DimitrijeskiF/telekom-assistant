"""Which tool fields a Message may have, by role, and adding up Usage."""

import pytest
from ai_service.llm.types import Message, ToolCall, Usage
from pydantic import ValidationError

CALL = ToolCall(id="call_1", name="get_bill", arguments="{}")


def test_assistant_may_carry_tool_calls_and_tool_a_tool_call_id() -> None:
    Message(role="assistant", content="", tool_calls=(CALL,))
    Message(role="tool", content="{}", tool_call_id=CALL.id)


def test_tool_message_needs_a_tool_call_id() -> None:
    with pytest.raises(ValidationError, match="tool messages need a tool_call_id"):
        Message(role="tool", content="{}")


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_only_tool_messages_have_a_tool_call_id(role: str) -> None:
    with pytest.raises(ValidationError, match="only they can have one"):
        Message(role=role, content="x", tool_call_id="call_1")  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["system", "user", "tool"])
def test_only_assistant_messages_have_tool_calls(role: str) -> None:
    with pytest.raises(ValidationError, match="only assistant messages can have tool_calls"):
        Message(role=role, content="x", tool_calls=(CALL,), tool_call_id="c")  # type: ignore[arg-type]


def test_usage_adds_up_and_a_sum_with_an_estimate_is_estimated() -> None:
    counted = Usage(input_tokens=10, output_tokens=2)
    estimated = Usage(input_tokens=5, output_tokens=1, estimated=True)

    assert counted + counted == Usage(input_tokens=20, output_tokens=4)
    assert counted + estimated == Usage(input_tokens=15, output_tokens=3, estimated=True)
