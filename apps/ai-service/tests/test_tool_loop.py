"""run_tool_loop against a scripted fake LLMProvider and a fake tool. No model is called."""

import json
from collections.abc import Iterator, Sequence

import pytest
from ai_service.llm.budget import ContextOverflowError
from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolCall, ToolSpec, Usage
from ai_service.tools.loop import (
    LIMIT_ANSWER,
    MAX_ROUNDS,
    Tool,
    ToolError,
    ToolLoopResult,
    ToolRun,
    run_tool_loop,
)
from pydantic import BaseModel, ConfigDict, Field

MESSAGES = [Message(role="system", content="SYS"), Message(role="user", content="Q")]


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z]+$")


class FakeTool:
    """A `lookup` tool that records the arguments it was called with. A key in `errors` raises
    ToolError with that message instead of returning."""

    def __init__(self, errors: dict[str, str] | None = None) -> None:
        self.received: list[LookupArgs] = []
        self._errors = errors or {}

    def handler(self, args: LookupArgs) -> str:
        self.received.append(args)
        if args.key in self._errors:
            raise ToolError(self._errors[args.key])
        return json.dumps({"value": args.key.upper()})

    def tool(self) -> Tool[LookupArgs]:
        return Tool(
            name="lookup", description="Look up a key.", args_model=LookupArgs, handler=self.handler
        )


class ScriptedProvider:
    """chat() answers from a script: a str is a text answer, a tuple of ToolCalls a reply that asks
    for them. Records the messages and tools of every call. stream() streams chat()'s reply: its
    text in two chunks, then the result."""

    def __init__(self, *replies: str | tuple[ToolCall, ...]) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []
        self.tools: list[list[ToolSpec] | None] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        self.calls.append(list(messages))
        self.tools.append(None if tools is None else list(tools))
        reply = self._replies.pop(0)
        return ChatResult(
            content=reply if isinstance(reply, str) else "",
            model="fake-model",
            usage=Usage(input_tokens=10, output_tokens=2),
            latency_ms=5.0,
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
        raise NotImplementedError


def call(arguments: str, name: str = "lookup", call_id: str = "call_1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def run(
    provider: ScriptedProvider, tools: Sequence[Tool[LookupArgs]], max_input_tokens: int = 4000
) -> ToolLoopResult:
    return run_tool_loop(
        provider,
        MESSAGES,
        tools,
        max_input_tokens=max_input_tokens,
        temperature=0.2,
        max_tokens=100,
    )


def error_of(output: str) -> str:
    return json.loads(output)["error"]


def test_runs_the_tool_sends_the_result_back_and_returns_the_answer() -> None:
    fake = FakeTool()
    tool_call = call('{"key": "abc"}')
    provider = ScriptedProvider((tool_call,), "ABC it is.")

    result = run(provider, [fake.tool()])

    assert result.answer == "ABC it is."
    assert fake.received == [LookupArgs(key="abc")]
    expected_turn = (
        Message(role="assistant", content="", tool_calls=(tool_call,)),
        Message(role="tool", content='{"value": "ABC"}', tool_call_id="call_1"),
        Message(role="assistant", content="ABC it is."),
    )
    assert result.messages == expected_turn
    # The second request is the first plus the call and its result.
    assert provider.calls[1] == [*MESSAGES, *expected_turn[:2]]
    assert provider.tools == [[fake.tool().spec]] * 2
    assert result.tool_runs == (ToolRun(tool_call, '{"value": "ABC"}'),)
    assert len(result.results) == 2
    assert not result.hit_limit


@pytest.mark.parametrize(
    ("arguments", "detail"),
    [
        ('{"key": "ABC!"}', "key: String should match pattern"),
        ('{"key": ', "arguments: Invalid JSON"),
        ("{}", "key: Field required"),
        ('{"key": "abc", "x": 1}', "x: Extra inputs are not permitted"),
    ],
    ids=["bad-value", "broken-json", "missing-key", "extra-key"],
)
def test_invalid_arguments_go_back_to_the_model_as_an_error(arguments: str, detail: str) -> None:
    fake = FakeTool()
    provider = ScriptedProvider((call(arguments),), "Sorry.")

    result = run(provider, [fake.tool()])

    assert fake.received == []  # the handler never sees invalid arguments
    error = error_of(result.tool_runs[0].output)
    assert error.startswith(f"invalid arguments for lookup: {detail}")
    assert provider.calls[1][-1].content == result.tool_runs[0].output  # the model got the error
    assert result.answer == "Sorry."


def test_unknown_tool_goes_back_to_the_model_as_an_error() -> None:
    fake = FakeTool()
    provider = ScriptedProvider((call("{}", name="delete_account"),), "I can't do that.")

    result = run(provider, [fake.tool()])

    assert error_of(result.tool_runs[0].output) == (
        "unknown tool 'delete_account'; available tools: lookup"
    )
    assert fake.received == []
    assert result.answer == "I can't do that."


def test_tool_error_goes_back_to_the_model_as_an_error() -> None:
    fake = FakeTool(errors={"gone": "no such key"})
    provider = ScriptedProvider((call('{"key": "gone"}'),), "Not found.")

    result = run(provider, [fake.tool()])

    assert error_of(result.tool_runs[0].output) == "no such key"


def test_model_can_correct_itself_after_an_error() -> None:
    fake = FakeTool()
    provider = ScriptedProvider(
        (call('{"key": "ABC"}', call_id="call_1"),),
        (call('{"key": "abc"}', call_id="call_2"),),
        "ABC.",
    )

    result = run(provider, [fake.tool()])

    assert fake.received == [LookupArgs(key="abc")]
    assert result.answer == "ABC."
    assert len(result.results) == MAX_ROUNDS


def test_stops_after_max_rounds_with_the_fallback_answer() -> None:
    fake = FakeTool()
    provider = ScriptedProvider(
        *[(call('{"key": "abc"}', call_id=f"call_{n}"),) for n in range(1, MAX_ROUNDS + 1)]
    )

    result = run(provider, [fake.tool()])

    assert len(provider.calls) == MAX_ROUNDS
    # The calls of the last round are not run: no model call is left to read their results.
    assert len(fake.received) == MAX_ROUNDS - 1
    assert result.hit_limit
    assert result.answer == LIMIT_ANSWER
    assert result.messages[-1] == Message(role="assistant", content=LIMIT_ANSWER)
    # Every call left in the history has its result, so the next turn is a valid request.
    call_ids = [c.id for m in result.messages for c in m.tool_calls]
    result_ids = [m.tool_call_id for m in result.messages if m.role == "tool"]
    assert call_ids == result_ids == ["call_1", "call_2"]


def test_several_calls_in_one_reply_each_get_a_result_in_order() -> None:
    fake = FakeTool(errors={"bad": "boom"})
    calls = (call('{"key": "abc"}', call_id="a"), call('{"key": "bad"}', call_id="b"))
    provider = ScriptedProvider(calls, "Done.")

    result = run(provider, [fake.tool()])

    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["a", "b"]
    assert tool_messages[0].content == '{"value": "ABC"}'
    assert error_of(tool_messages[1].content) == "boom"


def test_without_tools_it_is_one_plain_call() -> None:
    provider = ScriptedProvider("Hello.")

    result = run(provider, [])

    assert provider.tools == [None]
    assert result.answer == "Hello."
    assert result.messages == (Message(role="assistant", content="Hello."),)
    assert result.tool_runs == ()


def test_streams_the_text_and_reports_each_tool_run_as_it_happens() -> None:
    tool_call = call('{"key": "abc"}')
    provider = ScriptedProvider((tool_call,), "ABC it is.")
    seen: list[str | ToolRun] = []

    result = run_tool_loop(
        provider,
        MESSAGES,
        [FakeTool().tool()],
        max_input_tokens=4000,
        temperature=0.2,
        max_tokens=100,
        on_text=seen.append,
        on_tool_run=seen.append,
    )

    # The tool ran (and was reported) before the answer's first chunk arrived.
    assert seen == [ToolRun(tool_call, '{"value": "ABC"}'), "ABC i", "t is."]
    assert result.answer == "ABC it is."


class NoResultProvider(ScriptedProvider):
    """A broken provider whose stream ends without its ChatResult."""

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        yield "Hi"


def test_a_stream_without_a_result_is_an_error() -> None:
    with pytest.raises(LLMError, match="ended without a result"):
        run(NoResultProvider(), [])


def test_a_tool_result_too_big_for_the_budget_raises() -> None:
    huge = Tool(
        name="lookup", description="d", args_model=LookupArgs, handler=lambda _args: "x" * 10_000
    )
    provider = ScriptedProvider((call('{"key": "abc"}'),), "never sent")

    with pytest.raises(ContextOverflowError):
        run(provider, [huge], max_input_tokens=200)

    assert len(provider.calls) == 1  # the oversized second request was never sent
