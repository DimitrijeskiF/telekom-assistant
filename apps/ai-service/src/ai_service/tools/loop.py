"""The tool-calling loop, by hand: call the model with the tools, run the calls it asks for, send it
the results, and repeat until it answers in text or MAX_ROUNDS model calls have been made.

The model only ever proposes a call. Which code runs, and with which validated arguments, is decided
here; anything the model gets wrong goes back to it as an error result instead of raising."""

import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from pydantic import BaseModel, ValidationError

from ai_service.llm.budget import fit_history
from ai_service.llm.provider import LLMError, LLMProvider
from ai_service.llm.structured import describe_errors
from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolCall, ToolSpec

logger = logging.getLogger(__name__)

# Model calls per user message. One call to pick a tool and one to answer from its result is the
# usual case; the third leaves room for a corrected call after an error result. Each call is a full
# round trip through the model, so this also bounds the latency and cost of one turn.
MAX_ROUNDS = 3

# The answer when the model still asks for tools in the last round. Fixed text, not one more call
# without tools: the reply would be just as unpredictable, and the turn would cost a fourth call.
LIMIT_ANSWER = (
    "Sorry, I could not complete that request. Please try again, or ask for a human agent."
)


class ToolError(Exception):
    """An expected failure the model should hear about (no bill for that month, system down). The
    message goes to the model as the tool's result, so it must not contain internal details."""


@dataclass(frozen=True)
class Tool[ArgsT: BaseModel]:
    """A tool the model may call. `args_model` both validates the model's arguments and produces
    the JSON schema the model is shown, so the two cannot drift apart. `handler` gets validated
    arguments only, and returns the result as text (JSON) for the model."""

    name: str
    description: str
    args_model: type[ArgsT]
    handler: Callable[[ArgsT], str]

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.args_model.model_json_schema(),
        )


class ToolRun(NamedTuple):
    call: ToolCall
    output: str  # exactly what the model got back, an error result included


class ToolLoopResult(NamedTuple):
    answer: str
    # What this turn adds to the conversation after the user message: an assistant message with
    # tool_calls and one tool message per call for every round that ran tools, then the answer.
    messages: tuple[Message, ...]
    results: tuple[ChatResult, ...]  # one per model call, in order
    tool_runs: tuple[ToolRun, ...]
    dropped_turns: int  # oldest turns left out of the last request to fit the input budget
    hit_limit: bool  # True when the answer is LIMIT_ANSWER


def run_tool_loop(
    provider: LLMProvider,
    messages: Sequence[Message],
    tools: Sequence[Tool[Any]],
    *,
    max_input_tokens: int,
    temperature: float,
    max_tokens: int | None,
    on_text: Callable[[str], None] | None = None,
    on_tool_run: Callable[[ToolRun], None] | None = None,
) -> ToolLoopResult:
    """Answer the conversation `messages` (ending with the user's message), calling `tools` as the
    model asks. With no tools this is a single plain model call.

    Every model call streams. `on_text` gets the text chunks of every round as they arrive,
    including any text the model writes next to a tool call, and `on_tool_run` gets each tool call
    right after it ran, so a caller can show the turn while it happens.

    Every round trims the conversation to `max_input_tokens` with fit_history, because the tool
    results grow the newest turn. Raises ContextOverflowError when the newest turn alone no longer
    fits, and LLMError when a model call fails; nothing is returned for a turn that fails."""
    by_name = {tool.name: tool for tool in tools}
    specs = [tool.spec for tool in tools] or None
    new_messages: list[Message] = []
    results: list[ChatResult] = []
    runs: list[ToolRun] = []

    for round_number in range(1, MAX_ROUNDS + 1):
        sent, dropped_turns = fit_history([*messages, *new_messages], max_input_tokens)
        events = provider.stream(sent, temperature=temperature, max_tokens=max_tokens, tools=specs)
        result = _read_stream(events, on_text)
        results.append(result)

        if not result.tool_calls:
            new_messages.append(Message(role="assistant", content=result.content))
            return ToolLoopResult(
                result.content,
                tuple(new_messages),
                tuple(results),
                tuple(runs),
                dropped_turns,
                hit_limit=False,
            )
        if round_number == MAX_ROUNDS:
            # These calls are not run: no model call is left to read their results. Leaving them
            # out of the history also keeps every tool_call in it paired with a result.
            break

        new_messages.append(
            Message(role="assistant", content=result.content, tool_calls=result.tool_calls)
        )
        for call in result.tool_calls:
            run = ToolRun(call, run_tool(call, by_name))
            runs.append(run)
            new_messages.append(Message(role="tool", content=run.output, tool_call_id=call.id))
            if on_tool_run is not None:
                on_tool_run(run)

    logger.warning(
        "tool loop stopped after %d model calls; unanswered calls: %s",
        MAX_ROUNDS,
        [call.name for call in results[-1].tool_calls],
    )
    new_messages.append(Message(role="assistant", content=LIMIT_ANSWER))
    return ToolLoopResult(
        LIMIT_ANSWER,
        tuple(new_messages),
        tuple(results),
        tuple(runs),
        dropped_turns,
        hit_limit=True,
    )


def _read_stream(
    events: Iterator[StreamEvent], on_text: Callable[[str], None] | None
) -> ChatResult:
    """Pass the text chunks of one streamed reply to `on_text` and return its final ChatResult."""
    for event in events:
        if isinstance(event, ChatResult):
            return event
        if on_text is not None:
            on_text(event)
    raise LLMError("the model's stream ended without a result")


def run_tool(call: ToolCall, tools: Mapping[str, Tool[Any]]) -> str:
    """Run one call and return what the model gets back. An unknown tool, arguments that are not
    valid JSON or do not match the tool's arguments model, and a ToolError all become an error
    result, so the model can correct itself in the next round. Any other exception is a bug in the
    tool and propagates."""
    tool = tools.get(call.name)
    if tool is None:
        available = ", ".join(tools) or "none"
        return _error(f"unknown tool {call.name!r}; available tools: {available}")
    try:
        args = tool.args_model.model_validate_json(call.arguments)
    except ValidationError as exc:
        errors = describe_errors(exc, root="arguments")
        return _error(f"invalid arguments for {call.name}: {errors}")
    try:
        return tool.handler(args)
    except ToolError as exc:
        return _error(str(exc))


def _error(message: str) -> str:
    # ensure_ascii=False: a Cyrillic value stays as it is. ASCII escapes (backslash-u and four hex
    # digits per letter) would cost several tokens per letter and are harder for the model to read.
    return json.dumps({"error": message}, ensure_ascii=False)
